from typing import Hashable, List, Optional, Sequence

from vectraflow.model.embeddings import EmbeddingType
from vectraflow.op.embeddings_op.base import DEFAULT_EMBEDDING_BATCH_SIZE, EmbeddingComputeMixin
from vectraflow.op.group_by_impl.group_by_impl import StaticGroupByImpl


class StaticGroupByEmbeddingImpl(EmbeddingComputeMixin, StaticGroupByImpl):
    """
    Static group-by that assigns each tuple to the predefined group whose
    embedding is closest.

    Same contract as :class:`~vectraflow.op.group_by_impl.static_llm_group_by_impl.StaticLLMGroupByImpl`,
    with cosine similarity standing in for the LLM classification call.
    """

    def __init__(
        self,
        input_schema: dict,
        values: List[str],
        embedding_type: EmbeddingType = EmbeddingType.OPEN_AI,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        text_fields: Optional[Sequence[str]] = None,
    ):
        if not values:
            raise ValueError("StaticGroupByEmbeddingImpl requires at least one group value.")

        super().__init__(values=values)
        self.input_schema = input_schema
        self._init_embedding(
            embedding_type=embedding_type,
            embedding_model=embedding_model,
            embedding_base_url=embedding_base_url,
            embedding_batch_size=embedding_batch_size,
            text_fields=text_fields or list(input_schema.keys()),
        )

    async def assign_groups(self, tuples: List[dict]) -> List[Hashable]:
        texts = [
            self.build_text(tuple_data, include_field_names=True) for tuple_data in tuples
        ]
        similarities = await self.similarity_matrix(texts, self.values)
        return [self.values[index] for index in similarities.argmax(axis=1)]

    def clone(self) -> "StaticGroupByEmbeddingImpl":
        return StaticGroupByEmbeddingImpl(
            input_schema=self.input_schema,
            values=self.values,
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            embedding_batch_size=self.embedding_batch_size,
            text_fields=self.text_fields,
        )
