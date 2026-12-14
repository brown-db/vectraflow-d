from typing import List, Optional, Sequence

from vectraflow.model.embeddings import EmbeddingType
from vectraflow.op.embeddings_op.base import DEFAULT_EMBEDDING_BATCH_SIZE, EmbeddingComputeMixin
from vectraflow.op.topk import ScoredTopKOp


class EmbeddingTopKOp(EmbeddingComputeMixin, ScoredTopKOp):
    """
    Top-k where cosine similarity to a topic description is the score.

    Ranking, grouping and padding come from :class:`ScoredTopKOp`, so this is
    a drop-in alternative to :class:`~vectraflow.op.llm_topk.LLMTopKOp` that
    swaps the LLM scorer for an embedding scorer.
    """

    def __init__(
        self,
        k: int,
        input_schema: dict,
        topic_description: str,
        reverse: bool = True,
        output_schema: Optional[dict] = None,
        embedding_type: EmbeddingType = EmbeddingType.OPEN_AI,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        text_fields: Optional[Sequence[str]] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        group_id: Optional[str] = None,
    ):
        super().__init__(
            k=k,
            input_schema=input_schema,
            output_schema=output_schema or {"llm_score": float},
            reverse=reverse,
            enable_metrics=enable_metrics,
            instance_name=instance_name,
            group_id=group_id,
        )
        self.topic_description = topic_description
        self._init_embedding(
            embedding_type=embedding_type,
            embedding_model=embedding_model,
            embedding_base_url=embedding_base_url,
            embedding_batch_size=embedding_batch_size,
            text_fields=text_fields or self.string_fields(input_schema),
        )

    @property
    def reference_texts(self) -> List[str]:
        return [self.topic_description] if self.topic_description else []

    async def score_tuples(self, tuples: List[dict]) -> List[float]:
        if not self.topic_description:
            return [0.0] * len(tuples)

        texts = [
            self.build_text(tuple_data)
            for tuple_data in self._strip_internal_fields(tuples)
        ]
        similarities = await self.similarity_matrix(texts, self.reference_texts)
        return [float(score) for score in similarities[:, 0]]

    def clone(self) -> "EmbeddingTopKOp":
        return EmbeddingTopKOp(
            k=self.k,
            input_schema=self.input_schema,
            topic_description=self.topic_description,
            reverse=self.reverse,
            output_schema=self.output_schema,
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            embedding_batch_size=self.embedding_batch_size,
            text_fields=self.text_fields,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            group_id=self.group_id,
        )
