import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

from vectraflow.generator.generator import GroundTruthData
from vectraflow.model.embeddings import EmbeddingType
from vectraflow.model.model import ModelType
from vectraflow.op.cts_topk.heaps import route_prompt_indices
from vectraflow.op.cts_topk.llm import CtsTopKOp
from vectraflow.op.embeddings_op.base import (
    DEFAULT_EMBEDDING_BATCH_SIZE,
    EmbeddingComputeMixin,
)

class RoutedCtsTopKOp(CtsTopKOp, EmbeddingComputeMixin):
    """SP-LLM top-k with an embedding router in front of the stored prompts.

    Each tuple is embedded once, compared to the holding topics, and only the
    routed (tuple, prompt) pairs call the LLM. Unrouted pairs keep score 0.
    """

    def __init__(
        self,
        k: int,
        input_schema: dict,
        values: List[str],
        model_type: ModelType,
        scoring_instruction_template: Union[str, List[str]] = None,
        topic_descriptions: Optional[List[str]] = None,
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
        embedding_type: EmbeddingType = EmbeddingType.SENTENCE_TRANSFORMERS,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        text_fields: Optional[Sequence[str]] = None,
        entity_field: str = "stock_symbol",
        route_threshold: float = 0.35,
        route_margin: float = 0.0,
        route_top_m: int = 1,
        always_route_entity: bool = True,
        route_mode: str = "topm",
    ):
        if topic_descriptions is None:
            raise ValueError("topic_descriptions are required for embedding routing")
        if len(values) != len(topic_descriptions):
            raise ValueError(
                f"Number of values ({len(values)}) must match number of "
                f"topic descriptions ({len(topic_descriptions)})"
            )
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
        default_fields = (
            ["text"] if "text" in input_schema else self.string_fields(input_schema)
        )
        self._init_embedding(
            embedding_type=embedding_type,
            embedding_model=embedding_model,
            embedding_base_url=embedding_base_url,
            embedding_batch_size=embedding_batch_size,
            text_fields=list(text_fields) if text_fields else default_fields,
        )
        self.topic_descriptions = list(topic_descriptions)
        self.entity_field = entity_field
        self.route_threshold = float(route_threshold)
        self.route_margin = float(route_margin)
        self.route_top_m = max(0, int(route_top_m))
        self.always_route_entity = always_route_entity
        self.route_mode = str(route_mode).strip().lower()
        self.routed_pairs = 0
        self.candidate_pairs = 0
        self.route_log: List[dict] = []

    def _route_tuple(self, similarities: Sequence[float], tuple_data: dict) -> List[int]:
        return route_prompt_indices(
            similarities,
            self.values,
            entity=tuple_data.get(self.entity_field),
            threshold=self.route_threshold,
            margin=self.route_margin,
            top_m=self.route_top_m,
            always_route_entity=self.always_route_entity,
            mode=self.route_mode,
        )

    def _record_route(self, tuple_data: dict, prompt_idxs: Sequence[int]) -> None:
        self.route_log.append(
            {
                "id": str(tuple_data.get("id") or tuple_data.get("__id__") or ""),
                "entity": str(tuple_data.get(self.entity_field) or "").upper(),
                "routed": [str(self.values[i]).upper() for i in prompt_idxs],
            }
        )

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples or not self.prompts:
            return None

        start_time = time.time()
        stripped = self._strip_internal_fields(tuples)
        n_prompts = len(self.prompts)
        scores_by_prompt: List[List[float]] = [
            [0.0] * len(stripped) for _ in range(n_prompts)
        ]
        texts = [self.build_text(tuple_data) for tuple_data in stripped]
        try:
            similarities = await self.similarity_matrix(texts, self.topic_descriptions)
        except Exception as exc:
            print(
                f"Warning: {type(self).__name__} routing embeddings failed "
                f"({exc}); scoring every stored prompt"
            )
            similarities = None

        routed_cells: List[Tuple[int, int, str, dict]] = []
        for tuple_idx, tuple_data in enumerate(stripped):
            if similarities is None:
                prompt_idxs = list(range(n_prompts))
            else:
                prompt_idxs = self._route_tuple(
                    [float(score) for score in similarities[tuple_idx]],
                    tuple_data,
                )
            self.candidate_pairs += n_prompts
            self.routed_pairs += len(prompt_idxs)
            self._record_route(tuple_data, prompt_idxs)
            for prompt_idx in prompt_idxs:
                routed_cells.append(
                    (prompt_idx, tuple_idx, self.prompts[prompt_idx], tuple_data)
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

    def clone(self) -> "RoutedCtsTopKOp":
        cloned = RoutedCtsTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            values=self.values,
            model_type=self.model_type,
            scoring_instruction_template=self.scoring_instruction_template,
            topic_descriptions=self.topic_descriptions,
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
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            embedding_batch_size=self.embedding_batch_size,
            text_fields=self.text_fields,
            entity_field=self.entity_field,
            route_threshold=self.route_threshold,
            route_margin=self.route_margin,
            route_top_m=self.route_top_m,
            always_route_entity=self.always_route_entity,
            route_mode=self.route_mode,
        )
        cloned.routed_pairs = self.routed_pairs
        cloned.candidate_pairs = self.candidate_pairs
        cloned.route_log = list(self.route_log)
        return cloned
