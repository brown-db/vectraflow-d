"""
Window Context for VectraFlow - Inspired by Apache Flink's design
"""
from typing import List, Dict, Any, Optional, TYPE_CHECKING
from dataclasses import dataclass
from abc import ABC, abstractmethod
import copy
import time

if TYPE_CHECKING:
    from vectraflow.generator.generator import GroundTruthData


@dataclass
class WindowMetadata:
    """Metadata about a window"""
    window_id: str
    start_time: float
    end_time: float
    tuple_count: int
    group_key: Optional[str] = None


class WindowContext:
    """Context object passed to window functions - similar to Flink's Context"""
    
    def __init__(self, metadata: WindowMetadata, parent_operator=None):
        self.metadata = metadata
        self.parent_operator = parent_operator
        self._state: Dict[str, Any] = {}
    
    def get_window_id(self) -> str:
        return self.metadata.window_id
    
    def get_start_time(self) -> float:
        return self.metadata.start_time
    
    def get_end_time(self) -> float:
        return self.metadata.end_time
    
    def get_tuple_count(self) -> int:
        return self.metadata.tuple_count
    
    def get_group_key(self) -> Optional[str]:
        return self.metadata.group_key
    
    def get_state(self, key: str) -> Any:
        """Get state for this window"""
        return self._state.get(key)
    
    def set_state(self, key: str, value: Any):
        """Set state for this window"""
        self._state[key] = value
    
    def collect_result(self, result: Dict[str, Any]):
        """Collect result to parent operator"""
        if self.parent_operator:
            self.parent_operator._actual_results.append(result)


class StatelessWindowFunction(ABC):
    """What a completed window computes.

    The windowed operator owns the windowing and calls :meth:`process` once per
    completed window, so implementations only have to handle one window's worth
    of tuples and may keep no state between calls.
    """

    #: Whether :meth:`process` records its own metrics and evaluation records
    #: (through the context). The windowed operator then adds neither, so the
    #: two never double-count the same work.
    reports_own_results = False

    @abstractmethod
    async def process(self, 
                     elements: List[Dict[str, Any]], 
                     context: WindowContext) -> Optional[List[Dict[str, Any]]]:
        pass
    
    @abstractmethod
    def get_output_schema(self) -> Dict[str, Any]:
        pass

    def clone(self) -> 'StatelessWindowFunction':
        """A copy carrying the same configuration but none of the state.

        Configuration (schemas, thresholds, ground truth) is shared by reference
        because it is only ever read. Anything a subclass builds up while running
        has to be dropped instead, which is what :meth:`_reset_state` does — so a
        variant of a pipeline never inherits the original's results.
        """
        fresh = copy.copy(self)
        fresh._reset_state()
        return fresh

    def _reset_state(self) -> None:
        """Drop the state a clone must not inherit."""


class LegacyWindowFunctionAdapter(StatelessWindowFunction):
    """Adapts the older context-free :class:`~vectraflow.op.window.functions.WindowFunction`.

    Legacy window functions take no :class:`WindowContext` and expect a fresh
    clone per window. :class:`~vectraflow.op.window.windowed_op.WindowedOp`
    wraps them automatically; you only need this adapter if you construct a
    window function by hand outside the operator.
    """

    def __init__(self, window_function):
        from vectraflow.op.window.functions import WindowFunction

        if not isinstance(window_function, WindowFunction):
            raise TypeError(f"expected WindowFunction, got {type(window_function)!r}")
        self.inner = window_function

    async def process(
        self,
        elements: List[Dict[str, Any]],
        context: WindowContext,
    ) -> Optional[List[Dict[str, Any]]]:
        return await self.inner.clone().process(elements)

    def get_output_schema(self) -> Dict[str, Any]:
        return self.inner.get_output_schema()

    def clone(self) -> 'LegacyWindowFunctionAdapter':
        return LegacyWindowFunctionAdapter(self.inner.clone())

    def _reset_state(self) -> None:
        pass

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, 'inner'), name)


class ScoredTopKWindowFunction(StatelessWindowFunction):
    """
    Runs a :class:`~vectraflow.op.topk.ScoredTopKOp` over each window.

    Subclasses only build the operator; the windowing, per-window reset and
    result collection are the same whether the scores come from an LLM or from
    embeddings.
    """

    # The operator charges the batches it scores and the context carries every
    # scored tuple out as an evaluation record.
    reports_own_results = True

    def __init__(
        self,
        k: int,
        input_schema: dict,
        group_id: Optional[str] = None,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[Any] = None,
    ):
        self.k = k
        self.input_schema = input_schema
        self.group_id = group_id
        self.reverse = reverse
        self._output_schema = output_schema
        self.enable_metrics = enable_metrics
        self._instance_name = instance_name
        self.ground_truth_data = ground_truth_data
        self._topk_instance = None

    @abstractmethod
    def _build_topk_op(self):
        """Create the ScoredTopKOp this window function drives."""

    def _get_topk_instance(self):
        """One reusable operator, reset per window rather than rebuilt."""
        if self._topk_instance is None:
            self._topk_instance = self._build_topk_op()
        return self._topk_instance

    @property
    def topk_op(self):
        """The operator scoring these windows, or None before the first window.

        Deliberately does not build it: metric readers ask for this before the
        pipeline runs, and building would create a model client as a side effect
        of reading a counter.
        """
        return self._topk_instance

    def _reset_state(self) -> None:
        self._topk_instance = None

    def _tag_group_ids(self, elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.group_id:
            return elements
        tagged = []
        for element in elements:
            element_copy = element.copy()
            element_copy['__group_id__'] = str(element.get(self.group_id, "default"))
            tagged.append(element_copy)
        return tagged

    async def process(
        self,
        elements: List[Dict[str, Any]],
        context: WindowContext,
    ) -> Optional[List[Dict[str, Any]]]:
        if not elements:
            return None

        topk_op = self._get_topk_instance()
        topk_op.reset()

        await topk_op.process(self._tag_group_ids(elements))

        # Collect straight from the operator instead of finalize_and_get_results,
        # which would also stash the records on the operator and double-count them.
        output, evaluation_records = topk_op.collect_results(
            window_id=context.get_window_id()
        )
        for record in evaluation_records:
            context.collect_result(record)

        # Selection happens here rather than in the operator, so this is the only
        # place the emitted tuples can be counted. Without it the operator looks
        # like it emits nothing and the optimizer reads its selectivity as zero.
        if topk_op.metrics:
            topk_op.metrics.total_output_tuples += len(output)
        return output

    async def process_windows(
        self,
        windows: List[tuple],
    ) -> List[Dict[str, Any]]:
        """Score every ready window in one batch, then rank each window alone.

        Prompts do not depend on the window. A wave of 7 windows of 10 is 70
        tuples, sent up to the prompt batch at a time. Top-k is chosen from
        the scores that belong to that window.
        """
        pending = [
            (elements, context)
            for elements, context in windows
            if elements
        ]
        if not pending:
            return []
        if len(pending) == 1:
            return await self.process(pending[0][0], pending[0][1]) or []

        topk_op = self._get_topk_instance()
        # Continuous top-k keeps one heap per standing prompt. It has no single
        # score per tuple, so the batch path below does not apply.
        if not hasattr(topk_op, "score_tuples") or not hasattr(topk_op, "_buffer"):
            output: List[Dict[str, Any]] = []
            for elements, context in pending:
                window_output = await self.process(elements, context)
                if window_output:
                    output.extend(window_output)
            return output

        tagged: List[Dict[str, Any]] = []
        spans: List[tuple] = []
        for elements, context in pending:
            tagged_window = self._tag_group_ids(elements)
            start = len(tagged)
            tagged.extend(tagged_window)
            spans.append((start, len(tagged), tagged_window, context))

        started = time.time()
        try:
            scores = await topk_op.score_tuples(tagged)
            if len(scores) != len(tagged):
                raise ValueError(
                    f"score_tuples returned {len(scores)} scores for {len(tagged)} tuples."
                )
        except Exception as exc:
            print(f"Warning: {type(topk_op).__name__} scoring failed for windows: {exc}")
            output: List[Dict[str, Any]] = []
            for elements, context in pending:
                window_output = await self.process(elements, context)
                if window_output:
                    output.extend(window_output)
            return output

        if topk_op.enable_metrics and topk_op.metrics:
            topk_op.metrics.add_batch_metrics(
                batch_size=len(tagged),
                processing_latency=time.time() - started,
                queue_wait_time=0.0,
                output_size=0,
            )

        output = []
        for start, end, elements, context in spans:
            topk_op.reset()
            for tuple_data, score in zip(elements, scores[start:end]):
                topk_op._buffer(tuple_data, score)
            window_output, evaluation_records = topk_op.collect_results(
                window_id=context.get_window_id()
            )
            for record in evaluation_records:
                context.collect_result(record)
            if topk_op.metrics and window_output:
                topk_op.metrics.total_output_tuples += len(window_output)
            if window_output:
                output.extend(window_output)
        return output

    def get_output_schema(self) -> Dict[str, Any]:
        return self._output_schema if self._output_schema else {}

    def get_ground_truth_data(self):
        """Get ground truth data for evaluation"""
        return self.ground_truth_data


class LLMTopKWindowFunction(ScoredTopKWindowFunction):
    """Per-window top-k scored by an LLM."""

    def __init__(self,
                 k: int,
                 model_type: str,
                 scoring_instruction: str,
                 input_schema: dict,
                 group_id: Optional[str] = None,
                 reverse: bool = True,
                 output_schema: Optional[dict] = None,
                 tuple_batch_size: Optional[int] = None,
                 prompt_batch_size: Optional[int] = None,
                 enable_metrics: bool = True,
                 instance_name: Optional[str] = None,
                 ground_truth_data: Optional[Any] = None):
        super().__init__(
            k=k,
            input_schema=input_schema,
            group_id=group_id,
            reverse=reverse,
            output_schema=output_schema,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            ground_truth_data=ground_truth_data,
        )
        self.model_type = model_type
        self.scoring_instruction = scoring_instruction
        self.tuple_batch_size = tuple_batch_size
        self.prompt_batch_size = prompt_batch_size

    def _build_topk_op(self):
        from vectraflow.op.llm_topk import LLMTopKOp

        return LLMTopKOp(
            k=self.k,
            model_type=self.model_type,
            scoring_instruction_section=self.scoring_instruction,
            input_schema=self.input_schema,
            reverse=self.reverse,
            output_schema=self._output_schema,
            tuple_batch_size=self.tuple_batch_size,
            prompt_batch_size=self.prompt_batch_size,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
        )

    def apply_batch_sizes(self, tuple_batch_size: Optional[int] = None, prompt_batch_size: Optional[int] = None):
        """Apply batch sizes, dropping the operator so it picks them up."""
        if tuple_batch_size is not None:
            self.tuple_batch_size = tuple_batch_size
        if prompt_batch_size is not None:
            self.prompt_batch_size = prompt_batch_size
        self._reset_state()


class EmbeddingTopKWindowFunction(ScoredTopKWindowFunction):
    """Per-window top-k scored by embedding similarity to a topic description."""

    def __init__(self,
                 k: int,
                 input_schema: dict,
                 topic_description: str,
                 group_id: Optional[str] = None,
                 reverse: bool = True,
                 output_schema: Optional[dict] = None,
                 embedding_type: Any = None,
                 embedding_model: Optional[str] = None,
                 embedding_base_url: Optional[str] = None,
                 text_fields: Optional[list] = None,
                 enable_metrics: bool = True,
                 instance_name: Optional[str] = None,
                 ground_truth_data: Optional[Any] = None):
        super().__init__(
            k=k,
            input_schema=input_schema,
            group_id=group_id,
            reverse=reverse,
            output_schema=output_schema,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            ground_truth_data=ground_truth_data,
        )
        from vectraflow.model.embeddings import EmbeddingType

        self.topic_description = topic_description
        self.embedding_type = embedding_type or EmbeddingType.SENTENCE_TRANSFORMERS
        self.embedding_model = embedding_model
        self.embedding_base_url = embedding_base_url
        self.text_fields = text_fields

    def _build_topk_op(self):
        from vectraflow.op.embeddings_op import EmbeddingTopKOp

        return EmbeddingTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            topic_description=self.topic_description,
            reverse=self.reverse,
            output_schema=self._output_schema,
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            text_fields=self.text_fields,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
        )

    def apply_batch_sizes(self, tuple_batch_size: Optional[int] = None, prompt_batch_size: Optional[int] = None):
        """Embedding scoring has no prompt batching, so this is a no-op."""
        return


class CtsTopKWindowFunction(ScoredTopKWindowFunction):
    """Per-window continuous top-k scored by an LLM against stored prompts.

    Unlike :class:`LLMTopKWindowFunction`, grouping is by holding rather than
    by a tuple field. SP scores one prompt per holding; UP scores every
    holding in one prompt. Both keep a size-k heap per holding. ``group_id``
    still tags incoming tuples when a caller groups by a field as well.
    """

    def __init__(
        self,
        k: int,
        model_type: str,
        values: list,
        scoring_instruction_template=None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        unified: bool = False,
        input_schema: dict = None,
        group_id: Optional[str] = None,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[Any] = None,
        completion_model: Optional[str] = None,
        llm_concurrency: Optional[int] = None,
    ):
        super().__init__(
            k=k,
            input_schema=input_schema or {},
            group_id=group_id,
            reverse=reverse,
            output_schema=output_schema,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            ground_truth_data=ground_truth_data,
        )
        self.model_type = model_type
        self.values = list(values)
        self.scoring_instruction_template = scoring_instruction_template
        self.yaml_path = yaml_path
        self.mode = mode
        self.unified = unified
        self.tuple_batch_size = tuple_batch_size
        self.prompt_batch_size = prompt_batch_size
        self.completion_model = completion_model
        self.llm_concurrency = llm_concurrency

    def _build_topk_op(self):
        from vectraflow.op.cts_topk import CtsTopKOp

        return CtsTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            values=self.values,
            model_type=self.model_type,
            scoring_instruction_template=self.scoring_instruction_template,
            yaml_path=self.yaml_path,
            mode=self.mode,
            unified=self.unified,
            reverse=self.reverse,
            output_schema=self._output_schema,
            tuple_batch_size=self.tuple_batch_size,
            prompt_batch_size=self.prompt_batch_size,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            ground_truth_data=self.ground_truth_data,
            completion_model=self.completion_model,
            llm_concurrency=self.llm_concurrency,
        )

    def apply_batch_sizes(self, tuple_batch_size: Optional[int] = None, prompt_batch_size: Optional[int] = None):
        if tuple_batch_size is not None:
            self.tuple_batch_size = tuple_batch_size
        if prompt_batch_size is not None:
            self.prompt_batch_size = prompt_batch_size
        self._reset_state()


class EmbeddingCtsTopKWindowFunction(ScoredTopKWindowFunction):
    """Per-window continuous top-k scored by embedding similarity per topic."""

    def __init__(
        self,
        k: int,
        input_schema: dict,
        values: list,
        topic_descriptions: list,
        group_id: Optional[str] = None,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        embedding_type: Any = None,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        text_fields: Optional[list] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[Any] = None,
    ):
        super().__init__(
            k=k,
            input_schema=input_schema,
            group_id=group_id,
            reverse=reverse,
            output_schema=output_schema,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            ground_truth_data=ground_truth_data,
        )
        from vectraflow.model.embeddings import EmbeddingType

        self.values = list(values)
        self.topic_descriptions = list(topic_descriptions)
        self.embedding_type = embedding_type or EmbeddingType.SENTENCE_TRANSFORMERS
        self.embedding_model = embedding_model
        self.embedding_base_url = embedding_base_url
        self.text_fields = text_fields

    def _build_topk_op(self):
        from vectraflow.op.cts_topk import EmbeddingCtsTopKOp

        return EmbeddingCtsTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            values=self.values,
            topic_descriptions=self.topic_descriptions,
            reverse=self.reverse,
            output_schema=self._output_schema,
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            text_fields=self.text_fields,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
        )

    def apply_batch_sizes(self, tuple_batch_size: Optional[int] = None, prompt_batch_size: Optional[int] = None):
        return


class RoutedCtsTopKWindowFunction(CtsTopKWindowFunction):
    """SP-LLM top-k with embedding routing over stored holding prompts."""

    def __init__(
        self,
        k: int,
        model_type: str,
        values: list,
        topic_descriptions: list,
        scoring_instruction_template=None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        input_schema: dict = None,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[Any] = None,
        completion_model: Optional[str] = None,
        llm_concurrency: Optional[int] = None,
        embedding_type: Any = None,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        text_fields: Optional[list] = None,
        entity_field: str = "stock_symbol",
        route_threshold: float = 0.35,
        route_margin: float = 0.0,
        route_top_m: int = 1,
        always_route_entity: bool = True,
        route_mode: str = "topm",
    ):
        super().__init__(
            k=k,
            model_type=model_type,
            values=values,
            scoring_instruction_template=scoring_instruction_template,
            yaml_path=yaml_path,
            mode=mode,
            unified=False,
            input_schema=input_schema,
            reverse=reverse,
            output_schema=output_schema,
            tuple_batch_size=tuple_batch_size,
            prompt_batch_size=prompt_batch_size,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            ground_truth_data=ground_truth_data,
            completion_model=completion_model,
            llm_concurrency=llm_concurrency,
        )
        from vectraflow.model.embeddings import EmbeddingType

        self.topic_descriptions = list(topic_descriptions)
        self.embedding_type = embedding_type or EmbeddingType.SENTENCE_TRANSFORMERS
        self.embedding_model = embedding_model
        self.embedding_base_url = embedding_base_url
        self.text_fields = list(text_fields) if text_fields else None
        self.entity_field = entity_field
        self.route_threshold = route_threshold
        self.route_margin = route_margin
        self.route_top_m = route_top_m
        self.always_route_entity = always_route_entity
        self.route_mode = route_mode

    def _build_topk_op(self):
        from vectraflow.op.cts_topk import RoutedCtsTopKOp

        return RoutedCtsTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            values=self.values,
            model_type=self.model_type,
            scoring_instruction_template=self.scoring_instruction_template,
            topic_descriptions=self.topic_descriptions,
            yaml_path=self.yaml_path,
            mode=self.mode,
            reverse=self.reverse,
            output_schema=self._output_schema,
            tuple_batch_size=self.tuple_batch_size,
            prompt_batch_size=self.prompt_batch_size,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            ground_truth_data=self.ground_truth_data,
            completion_model=self.completion_model,
            llm_concurrency=self.llm_concurrency,
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            text_fields=self.text_fields,
            entity_field=self.entity_field,
            route_threshold=self.route_threshold,
            route_margin=self.route_margin,
            route_top_m=self.route_top_m,
            always_route_entity=self.always_route_entity,
            route_mode=self.route_mode,
        )


class JevTopKWindowFunction(ScoredTopKWindowFunction):
    """Per-window top-k scored by one Jev question."""

    def __init__(
        self,
        k: int,
        input_schema: dict,
        scoring_instruction: str,
        group_id: Optional[str] = None,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        question_type: str = "noul",
        criteria: Optional[dict] = None,
        positive_label: Optional[str] = None,
        prompt_batch_size: Optional[int] = None,
        text_fields: Optional[list] = None,
        include_field_names: bool = True,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[Any] = None,
        request_timeout_s: float = 120.0,
    ):
        super().__init__(
            k=k,
            input_schema=input_schema,
            group_id=group_id,
            reverse=reverse,
            output_schema=output_schema,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            ground_truth_data=ground_truth_data,
        )
        self.scoring_instruction = scoring_instruction
        self.model_name = model_name
        self.base_url = base_url
        self.question_type = question_type
        self.criteria = criteria
        self.positive_label = positive_label
        self.prompt_batch_size = prompt_batch_size
        self.text_fields = text_fields
        self.include_field_names = include_field_names
        self.request_timeout_s = request_timeout_s

    def _build_topk_op(self):
        from vectraflow.op.jev_topk import JevTopKOp

        return JevTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            scoring_instruction_section=self.scoring_instruction,
            reverse=self.reverse,
            output_schema=self._output_schema,
            model_name=self.model_name,
            base_url=self.base_url,
            question_type=self.question_type,
            criteria=self.criteria,
            positive_label=self.positive_label,
            prompt_batch_size=self.prompt_batch_size,
            text_fields=self.text_fields,
            include_field_names=self.include_field_names,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            group_id=self.group_id,
            request_timeout_s=self.request_timeout_s,
        )

    def apply_batch_sizes(self, tuple_batch_size: Optional[int] = None, prompt_batch_size: Optional[int] = None):
        if prompt_batch_size is not None:
            self.prompt_batch_size = prompt_batch_size
        self._reset_state()


class CtsJevTopKWindowFunction(ScoredTopKWindowFunction):
    """Per-window continuous top-k scored by one Jev question per value."""

    def __init__(
        self,
        k: int,
        input_schema: dict,
        values: list,
        scoring_instruction_template=None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        group_id: Optional[str] = None,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        question_type: str = "noul",
        criteria: Optional[dict] = None,
        positive_label: Optional[str] = None,
        prompt_batch_size: Optional[int] = None,
        text_fields: Optional[list] = None,
        include_field_names: bool = True,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[Any] = None,
        request_timeout_s: float = 120.0,
    ):
        super().__init__(
            k=k,
            input_schema=input_schema,
            group_id=group_id,
            reverse=reverse,
            output_schema=output_schema,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            ground_truth_data=ground_truth_data,
        )
        self.values = list(values)
        self.scoring_instruction_template = scoring_instruction_template
        self.yaml_path = yaml_path
        self.mode = mode
        self.model_name = model_name
        self.base_url = base_url
        self.question_type = question_type
        self.criteria = criteria
        self.positive_label = positive_label
        self.prompt_batch_size = prompt_batch_size
        self.text_fields = text_fields
        self.include_field_names = include_field_names
        self.request_timeout_s = request_timeout_s

    def _build_topk_op(self):
        from vectraflow.op.cts_topk import CtsJevTopKOp

        return CtsJevTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            values=self.values,
            scoring_instruction_template=self.scoring_instruction_template,
            yaml_path=self.yaml_path,
            mode=self.mode,
            reverse=self.reverse,
            output_schema=self._output_schema,
            model_name=self.model_name,
            base_url=self.base_url,
            question_type=self.question_type,
            criteria=self.criteria,
            positive_label=self.positive_label,
            prompt_batch_size=self.prompt_batch_size,
            text_fields=self.text_fields,
            include_field_names=self.include_field_names,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            request_timeout_s=self.request_timeout_s,
        )

    def apply_batch_sizes(self, tuple_batch_size: Optional[int] = None, prompt_batch_size: Optional[int] = None):
        if prompt_batch_size is not None:
            self.prompt_batch_size = prompt_batch_size
        self._reset_state()


class RoutedCtsJevTopKWindowFunction(CtsJevTopKWindowFunction):
    """Embedding-routed continuous top-k scored by Jev."""

    def __init__(
        self,
        k: int,
        input_schema: dict,
        values: list,
        topic_descriptions: list,
        scoring_instruction_template=None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        question_type: str = "noul",
        criteria: Optional[dict] = None,
        positive_label: Optional[str] = None,
        prompt_batch_size: Optional[int] = None,
        text_fields: Optional[list] = None,
        include_field_names: bool = True,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[Any] = None,
        request_timeout_s: float = 120.0,
        embedding_type: Any = None,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_batch_size: int = 64,
        entity_field: str = "stock_symbol",
        route_threshold: float = 0.35,
        route_margin: float = 0.0,
        route_top_m: int = 1,
        always_route_entity: bool = True,
        route_mode: str = "topm",
    ):
        super().__init__(
            k=k,
            input_schema=input_schema,
            values=values,
            scoring_instruction_template=scoring_instruction_template,
            yaml_path=yaml_path,
            mode=mode,
            reverse=reverse,
            output_schema=output_schema,
            model_name=model_name,
            base_url=base_url,
            question_type=question_type,
            criteria=criteria,
            positive_label=positive_label,
            prompt_batch_size=prompt_batch_size,
            text_fields=text_fields,
            include_field_names=include_field_names,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            ground_truth_data=ground_truth_data,
            request_timeout_s=request_timeout_s,
        )
        from vectraflow.model.embeddings import EmbeddingType

        self.topic_descriptions = list(topic_descriptions)
        self.embedding_type = embedding_type or EmbeddingType.SENTENCE_TRANSFORMERS
        self.embedding_model = embedding_model
        self.embedding_base_url = embedding_base_url
        self.embedding_batch_size = embedding_batch_size
        self.entity_field = entity_field
        self.route_threshold = route_threshold
        self.route_margin = route_margin
        self.route_top_m = route_top_m
        self.always_route_entity = always_route_entity
        self.route_mode = route_mode

    def _build_topk_op(self):
        from vectraflow.op.cts_topk import RoutedCtsJevTopKOp

        return RoutedCtsJevTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            values=self.values,
            topic_descriptions=self.topic_descriptions,
            scoring_instruction_template=self.scoring_instruction_template,
            yaml_path=self.yaml_path,
            mode=self.mode,
            reverse=self.reverse,
            output_schema=self._output_schema,
            model_name=self.model_name,
            base_url=self.base_url,
            question_type=self.question_type,
            criteria=self.criteria,
            positive_label=self.positive_label,
            prompt_batch_size=self.prompt_batch_size,
            text_fields=self.text_fields,
            include_field_names=self.include_field_names,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            request_timeout_s=self.request_timeout_s,
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            embedding_batch_size=self.embedding_batch_size,
            entity_field=self.entity_field,
            route_threshold=self.route_threshold,
            route_margin=self.route_margin,
            route_top_m=self.route_top_m,
            always_route_entity=self.always_route_entity,
            route_mode=self.route_mode,
        )


class JevGatedCtsTopKWindowFunction(CtsTopKWindowFunction):
    """Jev-gated continuous top-k: Jev admits pairs, the LLM scores them."""

    def __init__(
        self,
        k: int,
        model_type: str,
        values: list,
        scoring_instruction_template=None,
        jev_instruction_template=None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        input_schema: dict = None,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[Any] = None,
        completion_model: Optional[str] = None,
        llm_concurrency: Optional[int] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        question_type: str = "noul",
        criteria: Optional[dict] = None,
        positive_label: Optional[str] = None,
        threshold: float = 0.5,
        text_fields: Optional[list] = None,
        include_field_names: bool = True,
        request_timeout_s: float = 120.0,
        entity_field: Optional[str] = "stock_symbol",
    ):
        super().__init__(
            k=k,
            model_type=model_type,
            values=values,
            scoring_instruction_template=scoring_instruction_template,
            yaml_path=yaml_path,
            mode=mode,
            unified=False,
            input_schema=input_schema,
            reverse=reverse,
            output_schema=output_schema,
            tuple_batch_size=tuple_batch_size,
            prompt_batch_size=prompt_batch_size,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            ground_truth_data=ground_truth_data,
            completion_model=completion_model,
            llm_concurrency=llm_concurrency,
        )
        self.jev_instruction_template = jev_instruction_template
        self.model_name = model_name
        self.base_url = base_url
        self.question_type = question_type
        self.criteria = criteria
        self.positive_label = positive_label
        self.threshold = threshold
        self.text_fields = text_fields
        self.include_field_names = include_field_names
        self.request_timeout_s = request_timeout_s
        self.entity_field = entity_field

    def _build_topk_op(self):
        from vectraflow.op.cts_topk import JevGatedCtsTopKOp

        return JevGatedCtsTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            values=self.values,
            model_type=self.model_type,
            scoring_instruction_template=self.scoring_instruction_template,
            jev_instruction_template=self.jev_instruction_template,
            yaml_path=self.yaml_path,
            mode=self.mode,
            reverse=self.reverse,
            output_schema=self._output_schema,
            tuple_batch_size=self.tuple_batch_size,
            prompt_batch_size=self.prompt_batch_size,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            ground_truth_data=self.ground_truth_data,
            completion_model=self.completion_model,
            llm_concurrency=self.llm_concurrency,
            model_name=self.model_name,
            base_url=self.base_url,
            question_type=self.question_type,
            criteria=self.criteria,
            positive_label=self.positive_label,
            threshold=self.threshold,
            text_fields=self.text_fields,
            include_field_names=self.include_field_names,
            request_timeout_s=self.request_timeout_s,
            entity_field=self.entity_field,
        )
