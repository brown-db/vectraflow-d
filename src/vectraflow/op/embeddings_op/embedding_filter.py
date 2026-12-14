from typing import List, Optional, Sequence

from vectraflow.constants import OpType
from vectraflow.model.embeddings import EmbeddingType
from vectraflow.op.embeddings_op.base import DEFAULT_EMBEDDING_BATCH_SIZE, BaseEmbeddingOp


class EmbeddingFilterOp(BaseEmbeddingOp):
    """
    Filter tuples by embedding similarity to a single topic description.

    A tuple is kept when the cosine similarity between its text and the topic
    embedding is at least ``similarity_threshold``.
    """

    def __init__(
        self,
        input_schema: dict,
        topic_description: str,
        embedding_type: EmbeddingType = EmbeddingType.OPEN_AI,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        similarity_threshold: float = 0.7,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        text_fields: Optional[Sequence[str]] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
    ):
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
        self.op_type = OpType.FILTER
        self.topic_description = topic_description
        self.similarity_threshold = similarity_threshold

    @property
    def reference_texts(self) -> List[str]:
        return [self.topic_description] if self.topic_description else []

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
        if not self.topic_description:
            print("Warning: No topic description provided, returning all tuples")
            return tuples

        scores = await self.scores(tuples)
        return [
            tuple_data
            for tuple_data, score in zip(tuples, scores)
            if score >= self.similarity_threshold
        ]

    def clone(self) -> "EmbeddingFilterOp":
        return EmbeddingFilterOp(
            input_schema=self.input_schema,
            topic_description=self.topic_description,
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            similarity_threshold=self.similarity_threshold,
            embedding_batch_size=self.embedding_batch_size,
            text_fields=self.text_fields,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
        )
