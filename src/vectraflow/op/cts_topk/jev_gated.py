import asyncio
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

from vectraflow.generator.generator import GroundTruthData
from vectraflow.model.model import ModelType
from vectraflow.op.cts_filter.jev_scoring import _JevPromptScorer
from vectraflow.op.cts_filter.prompts import _tuple_log_id, expand_prompt_template
from vectraflow.op.cts_topk.llm import CtsTopKOp


class JevGatedCtsTopKOp(_JevPromptScorer, CtsTopKOp):
    """Cascade: Jev gate, then the LLM on admitted (tuple, prompt) pairs.

    Every standing prompt is scored by Jev. Pairs with P(yes) at least
    ``threshold`` are sent to the LLM, and that LLM score enters the heap.
    Unadmitted pairs score 0. This replaces the embedding router in
    :class:`~vectraflow.op.cts_topk.routed_llm.RoutedCtsTopKOp` with a Jev gate.

    ``scoring_instruction_template`` is the LLM rubric. ``jev_instruction_template``
    is the yes/no question; when omitted, the LLM text is reused.
    """

    def __init__(
        self,
        k: int,
        input_schema: dict,
        values: List[str],
        model_type: ModelType,
        scoring_instruction_template: Union[str, List[str]] = None,
        jev_instruction_template: Union[str, List[str]] = None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        in_context_examples: Optional[List[dict]] = None,
        tuple_batch_size: Optional[int] = None,
        prompt_batch_size: Optional[int] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[GroundTruthData] = None,
        completion_model: Optional[str] = None,
        llm_concurrency: Optional[int] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        question_type: str = "noul",
        criteria: Optional[Dict[str, str]] = None,
        positive_label: Optional[str] = None,
        threshold: float = 0.5,
        text_fields: Optional[Sequence[str]] = None,
        include_field_names: bool = True,
        request_timeout_s: float = 120.0,
        entity_field: Optional[str] = "stock_symbol",
    ):
        super().__init__(
            k=k,
            input_schema=input_schema,
            values=values,
            model_type=model_type,
            scoring_instruction_template=scoring_instruction_template,
            yaml_path=yaml_path,
            mode=mode,
            unified=False,
            reverse=reverse,
            output_schema=output_schema,
            in_context_examples=in_context_examples,
            tuple_batch_size=tuple_batch_size,
            prompt_batch_size=prompt_batch_size,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            ground_truth_data=ground_truth_data,
            completion_model=completion_model,
            llm_concurrency=llm_concurrency,
        )
        self._init_jev_scorer(
            input_schema=input_schema,
            model_name=model_name,
            base_url=base_url,
            question_type=question_type,
            criteria=criteria,
            positive_label=positive_label,
            threshold=threshold,
            prompt_batch_size=prompt_batch_size,
            text_fields=text_fields,
            include_field_names=include_field_names,
            enable_metrics=enable_metrics,
            request_timeout_s=request_timeout_s,
        )
        self.jev_instruction_template = jev_instruction_template
        if jev_instruction_template is None:
            self.jev_prompts = list(self.prompts)
        else:
            self.jev_prompts = expand_prompt_template(
                self.values, jev_instruction_template, kind="scoring"
            )
        self.entity_field = entity_field
        self.routed_pairs = 0
        self.candidate_pairs = 0
        self.route_log: List[dict] = []

    def get_generator_metrics_summary(self) -> str:
        return f"{super().get_generator_metrics_summary()}\n{self._jev_metrics_summary()}"

    async def cleanup(self):
        await super().cleanup()
        await self._close_jev()

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples or not self.prompts:
            return None

        start_time = time.time()
        stripped = self._strip_internal_fields(tuples)
        n_prompts = len(self.prompts)
        n = len(tuples)
        scores_by_prompt: List[List[float]] = [[0.0] * n for _ in range(n_prompts)]
        limit = max(1, self.prompt_batch_size // max(n_prompts, 1))

        async def _gate(prompt_idx: int) -> Tuple[int, List[bool]]:
            value = (
                self.values[prompt_idx]
                if prompt_idx < len(self.values)
                else f"prompt_{prompt_idx}"
            )
            try:
                flags = await self._jev_keep_flags(
                    tuples, self.jev_prompts[prompt_idx], max_concurrency=limit
                )
            except Exception as exc:
                print(
                    f"Warning: {type(self).__name__} Jev gate failed "
                    f"for value '{value}': {exc}"
                )
                flags = [False] * n
            return prompt_idx, flags

        gated = list(await asyncio.gather(*[_gate(idx) for idx in range(n_prompts)]))
        routed_cells: List[Tuple[int, int, str, dict]] = []
        admitted_by_tuple: List[List[str]] = [[] for _ in tuples]
        for prompt_idx, flags in gated:
            value = (
                self.values[prompt_idx]
                if prompt_idx < len(self.values)
                else f"prompt_{prompt_idx}"
            )
            self.candidate_pairs += n
            for tuple_idx, keep in enumerate(flags):
                if not keep:
                    continue
                self.routed_pairs += 1
                admitted_by_tuple[tuple_idx].append(str(value))
                routed_cells.append(
                    (prompt_idx, tuple_idx, self.prompts[prompt_idx], stripped[tuple_idx])
                )

        for tuple_data, admitted_values in zip(tuples, admitted_by_tuple):
            entity = ""
            if self.entity_field:
                entity = str(tuple_data.get(self.entity_field) or "")
            self.route_log.append(
                {
                    "id": _tuple_log_id(tuple_data),
                    "entity": entity,
                    "routed": admitted_values,
                }
            )

        async def _score_cell(
            prompt_idx: int, tuple_idx: int, prompt: str, tuple_data: dict
        ) -> Tuple[int, int, float]:
            value = (
                self.values[prompt_idx]
                if prompt_idx < len(self.values)
                else f"prompt_{prompt_idx}"
            )
            try:
                score = await self._score_one_against_prompt(tuple_data, prompt)
            except Exception as exc:
                print(
                    f"Warning: {type(self).__name__} scoring failed "
                    f"for value '{value}': {exc}"
                )
                score = 0.0
            return prompt_idx, tuple_idx, score

        if routed_cells:
            cells = await self._run_bounded(
                [
                    _score_cell(prompt_idx, tuple_idx, prompt, tuple_data)
                    for prompt_idx, tuple_idx, prompt, tuple_data in routed_cells
                ]
            )
            for prompt_idx, tuple_idx, score in cells:
                scores_by_prompt[prompt_idx][tuple_idx] = score

        for prompt_idx, scores in enumerate(scores_by_prompt):
            self._record_scores(tuples, prompt_idx, scores)

        if self.enable_metrics and self.metrics:
            self.metrics.add_batch_metrics(
                batch_size=len(tuples),
                processing_latency=time.time() - start_time,
                queue_wait_time=getattr(self, "_current_queue_wait_time", 0.0),
                output_size=0,
            )
        return None

    def clone(self) -> "JevGatedCtsTopKOp":
        cloned = JevGatedCtsTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            values=self.values,
            model_type=self.model_type,
            scoring_instruction_template=self.scoring_instruction_template,
            jev_instruction_template=self.jev_instruction_template,
            yaml_path=self.yaml_path,
            mode=self.mode,
            reverse=self.reverse,
            output_schema=self.output_schema,
            in_context_examples=self.in_context_examples,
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
        cloned.routed_pairs = self.routed_pairs
        cloned.candidate_pairs = self.candidate_pairs
        cloned.route_log = list(self.route_log)
        return cloned
