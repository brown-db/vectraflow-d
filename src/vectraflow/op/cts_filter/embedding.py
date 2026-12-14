from typing import List, Optional, Sequence

from vectraflow.constants import OpType
from vectraflow.model.embeddings import EmbeddingType
from vectraflow.op.embeddings_op.base import DEFAULT_EMBEDDING_BATCH_SIZE, BaseEmbeddingOp


class EmbeddingCtsFilterOp(BaseEmbeddingOp):
    """Filter by embedding similarity against one topic description per value.

    A tuple is kept when its similarity to any topic reaches
    ``similarity_threshold``.
    """

    def __init__(
        self,
        input_schema: dict,
        values: List[str],
        topic_descriptions: List[str],
        embedding_type: EmbeddingType = EmbeddingType.OPEN_AI,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        similarity_threshold: float = 0.7,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        text_fields: Optional[Sequence[str]] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
    ):
        if len(values) != len(topic_descriptions):
            raise ValueError(
                f"Number of values ({len(values)}) must match number of "
                f"topic descriptions ({len(topic_descriptions)})"
            )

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
        self.values = values
        self.topic_descriptions = topic_descriptions
        self.similarity_threshold = similarity_threshold

    @property
    def reference_texts(self) -> List[str]:
        return list(self.topic_descriptions)

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
        if not self.values or not self.topic_descriptions:
            print("Warning: No values or topic descriptions provided, returning all tuples")
            return tuples

        scores = await self.scores(tuples)
        return [
            tuple_data
            for tuple_data, score in zip(tuples, scores)
            if score >= self.similarity_threshold
        ]

    def clone(self) -> "EmbeddingCtsFilterOp":
        return EmbeddingCtsFilterOp(
            input_schema=self.input_schema,
            values=self.values,
            topic_descriptions=self.topic_descriptions,
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            similarity_threshold=self.similarity_threshold,
            embedding_batch_size=self.embedding_batch_size,
            text_fields=self.text_fields,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
        )
