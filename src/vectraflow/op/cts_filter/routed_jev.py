import asyncio
from typing import Dict, List, Optional, Sequence, Union

from vectraflow.model.embeddings import EmbeddingType
from vectraflow.op.cts_filter.jev import CtsJevFilterOp
from vectraflow.op.cts_filter.prompts import _unique_kept
from vectraflow.op.cts_filter.route import EmbeddingRouteMixin
from vectraflow.op.embeddings_op.base import DEFAULT_EMBEDDING_BATCH_SIZE, EmbeddingComputeMixin

class RoutedCtsJevFilterOp(CtsJevFilterOp, EmbeddingRouteMixin):
    """Cascade: embedding router, then Jev on the admitted (tuple, prompt) pairs.

    Unrouted pairs are false. A tuple is emitted when any admitted prompt has
    P(yes) at least ``threshold``.
    """

    def __init__(
        self,
        input_schema: dict,
        values: List[str],
        topic_descriptions: Optional[List[str]] = None,
        filter_instruction_template: Union[str, List[str]] = None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        question_type: str = "noul",
        criteria: Optional[Dict[str, str]] = None,
        positive_label: Optional[str] = None,
        threshold: float = 0.5,
        prompt_batch_size: Optional[int] = None,
        text_fields: Optional[Sequence[str]] = None,
        include_field_names: bool = True,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        request_timeout_s: float = 120.0,
        embedding_type: EmbeddingType = EmbeddingType.SENTENCE_TRANSFORMERS,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        entity_field: Optional[str] = None,
        route_threshold: float = 0.35,
        route_margin: float = 0.0,
        route_top_m: int = 1,
        always_route_entity: bool = False,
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
            input_schema=input_schema,
            values=values,
            filter_instruction_template=filter_instruction_template,
            yaml_path=yaml_path,
            mode=mode,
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
            instance_name=instance_name,
            request_timeout_s=request_timeout_s,
        )
        self._init_route(
            input_schema=input_schema,
            topic_descriptions=topic_descriptions,
            embedding_type=embedding_type,
            embedding_model=embedding_model,
            embedding_base_url=embedding_base_url,
            embedding_batch_size=embedding_batch_size,
            text_fields=text_fields,
            entity_field=entity_field,
            route_threshold=route_threshold,
            route_margin=route_margin,
            route_top_m=route_top_m,
            always_route_entity=always_route_entity,
            route_mode=route_mode,
        )

    async def embed(self, texts: Sequence[str]):
        """Same chunks as Emb→LLM, but off the event loop so Jev can run."""
        model = getattr(self.embedding_client, "model", None)
        if model is None or not hasattr(model, "encode"):
            return await EmbeddingComputeMixin.embed(self, texts)
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self.embedding_batch_size):
            chunk = list(texts[start : start + self.embedding_batch_size])
            raw = await asyncio.to_thread(
                model.encode,
                chunk,
                convert_to_numpy=False,
                show_progress_bar=False,
            )
            if hasattr(raw, "tolist"):
                rows = raw.tolist()
            else:
                rows = [
                    row.tolist() if hasattr(row, "tolist") else list(row) for row in raw
                ]
            vectors.extend(rows)
        return self.normalize(vectors)

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
        if not self.prompts:
            print("Warning: No prompts provided, returning all tuples")
            return tuples

        # Each article is embedded once, in the same chunks Emb→LLM uses.
        # Jev for a chunk runs while the next chunk is embedded. Prompts share
        # prompt_batch_size; one budget per prompt oversubscribes the server.
        matched = [False] * len(tuples)
        pending: Optional[asyncio.Task] = None
        step = max(1, self.embedding_batch_size)

        async def _score(offset: int, routed_by_prompt: Dict[int, List[int]]) -> None:
            active = [
                (idx, [offset + row for row in rows])
                for idx, rows in routed_by_prompt.items()
                if rows
            ]
            if not active:
                return
            limit = max(1, self.prompt_batch_size // len(active))

            async def _keep(prompt_idx: int, tuple_idxs: List[int]) -> List[int]:
                value = (
                    self.values[prompt_idx]
                    if prompt_idx < len(self.values)
                    else f"prompt_{prompt_idx}"
                )
                subset = [tuples[i] for i in tuple_idxs]
                try:
                    flags = await self._jev_keep_flags(
                        subset, self.prompts[prompt_idx], max_concurrency=limit
                    )
                except Exception as exc:
                    print(f"Warning: Jev filter failed for value '{value}': {exc}")
                    return []
                return [tuple_idxs[i] for i, keep in enumerate(flags) if keep]

            kept_groups = await asyncio.gather(
                *[_keep(prompt_idx, tuple_idxs) for prompt_idx, tuple_idxs in active]
            )
            for kept in kept_groups:
                for row_idx in kept:
                    matched[row_idx] = True

        for start in range(0, len(tuples), step):
            part = tuples[start : start + step]
            routed = await self._admitted_groups(part)
            if pending is not None:
                await pending
            pending = asyncio.create_task(_score(start, routed))
        if pending is not None:
            await pending
        return _unique_kept(tuples, matched)

    def clone(self) -> "RoutedCtsJevFilterOp":
        cloned = RoutedCtsJevFilterOp(
            input_schema=self.input_schema,
            values=self.values,
            topic_descriptions=self.topic_descriptions,
            filter_instruction_template=self.filter_instruction_template,
            yaml_path=self.yaml_path,
            mode=self.mode,
            model_name=self.model_name,
            base_url=self.base_url,
            question_type=self.question_type,
            criteria=self.criteria,
            positive_label=self.positive_label,
            threshold=self.threshold,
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
        cloned.routed_pairs = self.routed_pairs
        cloned.candidate_pairs = self.candidate_pairs
        cloned.route_log = list(self.route_log)
        return cloned
