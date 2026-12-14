from typing import Dict, List, Optional, Sequence

from vectraflow.model.embeddings import EmbeddingType
from vectraflow.op.cts_filter.prompts import _tuple_log_id, group_routed_prompt_indices
from vectraflow.op.embeddings_op.base import EmbeddingComputeMixin

class EmbeddingRouteMixin(EmbeddingComputeMixin):
    """Embedding router that admits a subset of (tuple, prompt) pairs."""

    def _init_route(
        self,
        *,
        input_schema: dict,
        topic_descriptions: Sequence[str],
        embedding_type: EmbeddingType,
        embedding_model: Optional[str],
        embedding_base_url: Optional[str],
        embedding_batch_size: int,
        text_fields: Optional[Sequence[str]],
        entity_field: Optional[str],
        route_threshold: float,
        route_margin: float,
        route_top_m: int,
        always_route_entity: bool,
        route_mode: str,
    ) -> None:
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
        from vectraflow.op.cts_topk.heaps import route_prompt_indices

        entity = tuple_data.get(self.entity_field) if self.entity_field else None
        return route_prompt_indices(
            similarities,
            self.values,
            entity=entity,
            threshold=self.route_threshold,
            margin=self.route_margin,
            top_m=self.route_top_m,
            always_route_entity=self.always_route_entity and self.entity_field is not None,
            mode=self.route_mode,
        )

    def _record_route(self, tuple_data: dict, prompt_idxs: Sequence[int]) -> None:
        entity = ""
        if self.entity_field:
            entity = str(tuple_data.get(self.entity_field) or "")
        self.route_log.append(
            {
                "id": _tuple_log_id(tuple_data),
                "entity": entity,
                "routed": [str(self.values[i]) for i in prompt_idxs],
            }
        )

    async def _admitted_groups(self, tuples: List[dict]) -> Dict[int, List[int]]:
        n_prompts = len(self.prompts)
        texts = [self.build_text(tuple_data) for tuple_data in tuples]
        try:
            similarities = await self.similarity_matrix(texts, self.topic_descriptions)
        except Exception as exc:
            print(
                f"Warning: {type(self).__name__} routing embeddings failed "
                f"({exc}); scoring every stored prompt"
            )
            similarities = None
        routed_by_prompt, per_tuple = group_routed_prompt_indices(
            tuples, similarities, n_prompts, self._route_tuple
        )
        for tuple_data, prompt_idxs in zip(tuples, per_tuple):
            self.candidate_pairs += n_prompts
            self.routed_pairs += len(prompt_idxs)
            self._record_route(tuple_data, prompt_idxs)
        return routed_by_prompt
