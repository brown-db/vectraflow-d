import asyncio
import time
from typing import Dict, List, Optional, Sequence, Union

from vectraflow.model.embeddings import EmbeddingType
from vectraflow.op.cts_filter.route import EmbeddingRouteMixin
from vectraflow.op.cts_topk.jev import CtsJevTopKOp
from vectraflow.op.embeddings_op.base import DEFAULT_EMBEDDING_BATCH_SIZE, EmbeddingComputeMixin


class RoutedCtsJevTopKOp(CtsJevTopKOp, EmbeddingRouteMixin):
    """Cascade: embedding router, then Jev on the admitted (tuple, prompt) pairs.

    Unrouted pairs score 0. Admitted pairs are ranked by P(yes). This is the
    embedding-routed continuous top-k with the LLM scorer replaced by Jev.
    """

    def __init__(
        self,
        k: int,
        input_schema: dict,
        values: List[str],
        topic_descriptions: Optional[List[str]] = None,
        scoring_instruction_template: Union[str, List[str]] = None,
        yaml_path: Optional[str] = None,
        mode: Optional[str] = None,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        question_type: str = "noul",
        criteria: Optional[Dict[str, str]] = None,
        positive_label: Optional[str] = None,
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
        entity_field: Optional[str] = "stock_symbol",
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
            request_timeout_s=request_timeout_s,
        )
        self._init_route(
            input_schema=input_schema,
            topic_descriptions=topic_descriptions,
            embedding_type=embedding_type,
            embedding_model=embedding_model,
            embedding_base_url=embedding_base_url,
            embedding_batch_size=embedding_batch_size,
            text_fields=self.text_fields,
            entity_field=entity_field,
            route_threshold=route_threshold,
            route_margin=route_margin,
            route_top_m=route_top_m,
            always_route_entity=always_route_entity,
            route_mode=route_mode,
        )

    async def embed(self, texts: Sequence[str]):
        """Encode off the event loop so an in-flight Jev batch can run during it."""
        model = getattr(self.embedding_client, "model", None)
        if model is None or not hasattr(model, "encode"):
            return await EmbeddingComputeMixin.embed(self, texts)
        raw = await asyncio.to_thread(
            model.encode,
            list(texts),
            convert_to_numpy=False,
            show_progress_bar=False,
        )
        if hasattr(raw, "tolist"):
            vectors = raw.tolist()
        elif hasattr(raw, "__iter__"):
            vectors = [
                row.tolist() if hasattr(row, "tolist") else list(row) for row in raw
            ]
        else:
            vectors = raw
        return self.normalize(vectors)

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples or not self.prompts:
            return None
        start_time = time.time()
        # One embedding call per tuple, same as embedding-only top-k.
        # Admitted pairs are scored in the background so those Jev calls overlap
        # the embeddings of the following tuples.
        n = len(tuples)
        scores_by_prompt = [[0.0] * n for _ in self.prompts]
        flush_every = 12
        queue: asyncio.Queue = asyncio.Queue()

        async def _flush(rows: List[tuple]) -> None:
            local_tuples = [row[1] for row in rows]
            admitted = {idx: [] for idx in range(len(self.prompts))}
            for local_idx, (_row_idx, _tuple_data, prompt_idxs) in enumerate(rows):
                for prompt_idx in prompt_idxs:
                    admitted[prompt_idx].append(local_idx)
            scored = await self._scores_by_prompt(local_tuples, admitted)
            for prompt_idx, column in enumerate(scored):
                for local_idx, score in enumerate(column):
                    scores_by_prompt[prompt_idx][rows[local_idx][0]] = score

        async def _worker() -> None:
            buffer: List[tuple] = []
            while True:
                item = await queue.get()
                if item is None:
                    if buffer:
                        await _flush(buffer)
                    return
                buffer.append(item)
                while True:
                    try:
                        nxt = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if nxt is None:
                        if buffer:
                            await _flush(buffer)
                        return
                    buffer.append(nxt)
                if len(buffer) >= flush_every:
                    rows, buffer = buffer, []
                    await _flush(rows)

        worker = asyncio.create_task(_worker())
        for row_idx, tuple_data in enumerate(tuples):
            one = await self._admitted_groups([tuple_data])
            prompt_idxs = [prompt_idx for prompt_idx, rows in one.items() if rows]
            await queue.put((row_idx, tuple_data, prompt_idxs))
        await queue.put(None)
        await worker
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

    def clone(self) -> "RoutedCtsJevTopKOp":
        cloned = RoutedCtsJevTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            values=self.values,
            topic_descriptions=self.topic_descriptions,
            scoring_instruction_template=self.scoring_instruction_template,
            yaml_path=self.yaml_path,
            mode=self.mode,
            reverse=self.reverse,
            output_schema=self.output_schema,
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
        cloned.routed_pairs = self.routed_pairs
        cloned.candidate_pairs = self.candidate_pairs
        cloned.route_log = list(self.route_log)
        return cloned
