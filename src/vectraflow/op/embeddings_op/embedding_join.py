from typing import List, Optional, Sequence

import numpy as np

from vectraflow.model.embeddings import EmbeddingType
from vectraflow.op.embeddings_op.base import DEFAULT_EMBEDDING_BATCH_SIZE, EmbeddingComputeMixin
from vectraflow.op.join import BatchJoinOp
from vectraflow.op.join_impl.join_impl import KeyedBatchJoinImpl


class EmbeddingBatchJoinImpl(EmbeddingComputeMixin, KeyedBatchJoinImpl):
    """
    Batch join that matches rows by embedding similarity instead of key equality.

    Same contract as :class:`~vectraflow.op.join_impl.join_impl.NestedLoopBatchJoinImpl`,
    with cosine similarity over the join keys standing in for exact equality,
    so it can join rows that refer to the same thing under different wording.
    """

    def __init__(
        self,
        left_join_keys: List[str],
        right_join_keys: List[str],
        output_schema: dict,
        embedding_type: EmbeddingType = EmbeddingType.OPEN_AI,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        similarity_threshold: float = 0.75,
        top_k_per_left: Optional[int] = None,
        similarity_field: Optional[str] = None,
        include_field_names: bool = True,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        embedding_client=None,
        strict_embeddings: bool = False,
    ):
        super().__init__(
            left_join_keys=left_join_keys,
            right_join_keys=right_join_keys,
            output_schema=output_schema,
        )
        self.similarity_threshold = float(similarity_threshold)
        self.top_k_per_left = top_k_per_left
        self.similarity_field = similarity_field
        self.include_field_names = include_field_names
        self._similarity_matrix: Optional[np.ndarray] = None
        self._init_embedding(
            embedding_type=embedding_type,
            embedding_model=embedding_model,
            embedding_base_url=embedding_base_url,
            embedding_batch_size=embedding_batch_size,
            embedding_client=embedding_client,
            strict_embeddings=strict_embeddings,
        )

    def _join_texts(self, tuples: Sequence[dict], keys: Sequence[str]) -> List[str]:
        return [
            self.build_text(tuple_data, fields=keys, include_field_names=self.include_field_names)
            for tuple_data in tuples
        ]

    async def match_indices(
        self,
        left_tuples: List[dict],
        right_tuples: List[dict],
    ) -> List[List[int]]:
        left_embeddings = await self.embed(self._join_texts(left_tuples, self.left_join_keys))
        right_embeddings = await self.embed(self._join_texts(right_tuples, self.right_join_keys))
        if left_embeddings.shape[1] != right_embeddings.shape[1]:
            raise ValueError("Left and right join embeddings must share the same dimensionality.")

        # Cached so build_output_tuple can report the score it matched on.
        self._similarity_matrix = left_embeddings @ right_embeddings.T

        matches = []
        for row in self._similarity_matrix:
            candidates = np.flatnonzero(row >= self.similarity_threshold)
            if self.top_k_per_left is not None:
                ordered = candidates[np.argsort(-row[candidates], kind="stable")]
                candidates = ordered[: max(0, int(self.top_k_per_left))]
            matches.append(candidates.tolist())
        return matches

    def build_output_tuple(
        self,
        left_tuple: dict,
        right_tuple: dict,
        left_index: int,
        right_index: int,
    ) -> dict:
        result_tuple = super().build_output_tuple(
            left_tuple, right_tuple, left_index, right_index
        )
        if self.similarity_field and self._similarity_matrix is not None:
            result_tuple[self.similarity_field] = float(
                self._similarity_matrix[left_index, right_index]
            )
        return result_tuple

    def clone(self) -> "EmbeddingBatchJoinImpl":
        return EmbeddingBatchJoinImpl(
            left_join_keys=self.left_join_keys,
            right_join_keys=self.right_join_keys,
            output_schema=self.output_schema,
            embedding_type=self.embedding_type,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            similarity_threshold=self.similarity_threshold,
            top_k_per_left=self.top_k_per_left,
            similarity_field=self.similarity_field,
            include_field_names=self.include_field_names,
            embedding_batch_size=self.embedding_batch_size,
            embedding_client=self._injected_embedding_client,
            strict_embeddings=self.strict_embeddings,
        )


class EmbeddingJoinOp(BatchJoinOp):
    """Batch join operator wired to :class:`EmbeddingBatchJoinImpl`."""

    def __init__(
        self,
        left_schema: dict,
        right_schema: dict,
        left_join_keys: List[str],
        right_join_keys: List[str],
        output_schema: dict,
        embedding_type: EmbeddingType = EmbeddingType.OPEN_AI,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        similarity_threshold: float = 0.75,
        top_k_per_left: Optional[int] = None,
        similarity_field: Optional[str] = None,
        include_field_names: bool = True,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        instance_name: Optional[str] = None,
    ):
        super().__init__(
            left_schema=dict(left_schema),
            right_schema=dict(right_schema),
            join_impl=EmbeddingBatchJoinImpl(
                left_join_keys=left_join_keys,
                right_join_keys=right_join_keys,
                output_schema=output_schema,
                embedding_type=embedding_type,
                embedding_model=embedding_model,
                embedding_base_url=embedding_base_url,
                similarity_threshold=similarity_threshold,
                top_k_per_left=top_k_per_left,
                similarity_field=similarity_field,
                include_field_names=include_field_names,
                embedding_batch_size=embedding_batch_size,
            ),
        )
        self._instance_name = instance_name
