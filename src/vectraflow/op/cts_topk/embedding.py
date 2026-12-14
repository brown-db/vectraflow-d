import time
from typing import Dict, List, Optional, Sequence, Tuple

from vectraflow.constants import OpType
from vectraflow.model.embeddings import EmbeddingType
from vectraflow.op.cts_topk.heaps import PromptMinHeaps, collect_prompt_heap_results
from vectraflow.op.embeddings_op.base import DEFAULT_EMBEDDING_BATCH_SIZE, BaseEmbeddingOp
from vectraflow.op.topk import ScoredTopKOp

class EmbeddingCtsTopKOp(BaseEmbeddingOp):
    """
    Continuous top-k scored by embedding similarity against several topics.

    Same heaps and emit path as :class:`CtsTopKOp`; cosine similarity is the
    score instead of an LLM.
    """

    def __init__(
        self,
        k: int,
        input_schema: dict,
        values: List[str],
        topic_descriptions: List[str],
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        embedding_type: EmbeddingType = EmbeddingType.OPEN_AI,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        text_fields: Optional[Sequence[str]] = None,
        similarity_threshold: Optional[float] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
    ):
        if len(values) != len(topic_descriptions):
            raise ValueError(
                f"Number of values ({len(values)}) must match number of "
                f"topic descriptions ({len(topic_descriptions)})"
            )
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")

        super().__init__(
            input_schema=input_schema,
            embedding_type=embedding_type,
            embedding_model=embedding_model,
            embedding_base_url=embedding_base_url,
            embedding_batch_size=embedding_batch_size,
            text_fields=text_fields,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
        )
        self.op_type = OpType.TOPK
        self.k = k
        self.values = list(values)
        self.topic_descriptions = list(topic_descriptions)
        self.reverse = reverse
        self.output_schema = output_schema or {"llm_score": float, "matched_value": str}
        self.score_field = "llm_score"
        self.similarity_threshold = (
            None if similarity_threshold is None else float(similarity_threshold)
        )
        self.heaps = PromptMinHeaps(k, len(self.topic_descriptions), reverse=reverse)
        self._eval_records: List[dict] = []

    @property
    def reference_texts(self) -> List[str]:
        return list(self.topic_descriptions)

    def ranked_groups(self) -> Dict[str, List[Tuple[float, int, dict]]]:
        """Per-topic heap contents, best first, as ``(score, order, tuple)``."""
        grouped: Dict[str, List[Tuple[float, int, dict]]] = {}
        for value, items in zip(self.values, self.heaps.ranked()):
            grouped[value] = [
                (score, index, dict(tuple_data))
                for index, (score, tuple_data) in enumerate(items)
            ]
        return grouped

    def reset(self):
        self.heaps.reset()
        self._eval_records.clear()
        self._actual_results.clear()

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
        if not self.topic_descriptions:
            return None

        start_time = time.time()
        texts = [
            self.build_text(tuple_data)
            for tuple_data in ScoredTopKOp._strip_internal_fields(tuples)
        ]
        similarities = await self.similarity_matrix(texts, self.reference_texts)
        for prompt_index, value in enumerate(self.values):
            scores = [float(score) for score in similarities[:, prompt_index]]
            for tuple_data, score in zip(tuples, scores):
                if self.similarity_threshold is not None and score < self.similarity_threshold:
                    continue
                self.heaps.admit(prompt_index, score, tuple_data)
                record = dict(tuple_data)
                record[self.score_field] = score
                record["matched_value"] = value
                self._eval_records.append(record)

        if self.enable_metrics and self.metrics:
            self.metrics.add_batch_metrics(
                batch_size=len(tuples),
                processing_latency=time.time() - start_time,
                queue_wait_time=getattr(self, "_current_queue_wait_time", 0.0),
                output_size=0,
            )
        return None

    def collect_results(self, window_id: Optional[str] = None):
        return collect_prompt_heap_results(
            self.heaps,
            self.values,
            self._eval_records,
            self.output_schema,
            self.score_field,
            window_id=window_id,
        )

    async def finalize_and_get_results(self) -> List[dict]:
        output, evaluation_records = self.collect_results()
        self._actual_results.extend(evaluation_records)
        return output

    async def run(self):
        try:
            while True:
                tuples = await self._get_input_batch()
                if tuples is None:
                    results = await self.finalize_and_get_results()
                    if results:
                        await self._put_output_batch(results)
                    break
                await self.process(tuples)
        except Exception as exc:
            self._print_exception_info(exc)
        finally:
            if self.output_queue:
                await self.output_queue.put(None)

    def clone(self) -> "EmbeddingCtsTopKOp":
        return EmbeddingCtsTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            values=self.values,
            topic_descriptions=self.topic_descriptions,
            reverse=self.reverse,
            output_schema=self.output_schema,
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            embedding_batch_size=self.embedding_batch_size,
            text_fields=self.text_fields,
            similarity_threshold=self.similarity_threshold,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
        )
