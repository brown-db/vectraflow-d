"""
Shared foundation for embedding-based operators.

Every embedding operator needs the same four things: an embedding client, batched
encoding, L2 normalization so a dot product is a cosine similarity, and a lazily
computed set of reference vectors that incoming tuples are scored against.

``EmbeddingComputeMixin`` owns that machinery. It deliberately does not inherit
from ``Op`` so the same code backs the implementation classes that plug into
other operators (``GroupByImpl``, ``BatchJoinImpl``).

``BaseEmbeddingOp`` is the master class for embedding operators themselves.
"""

from __future__ import annotations

from abc import ABC
from typing import List, Optional, Sequence

import numpy as np

from vectraflow.model.embeddings import Embedding, EmbeddingFactory, EmbeddingType
from vectraflow.op.op import Op

DEFAULT_EMBEDDING_BATCH_SIZE = 64


class EmbeddingComputeMixin:
    """Embedding client, batched encoding, normalization and text extraction."""

    def _init_embedding(
        self,
        embedding_type: EmbeddingType = EmbeddingType.OPEN_AI,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        text_fields: Optional[Sequence[str]] = None,
        embedding_client=None,
        strict_embeddings: bool = False,
    ) -> None:
        self.embedding_type = embedding_type
        self.embedding_model = embedding_model
        self.embedding_base_url = embedding_base_url
        self.embedding_batch_size = max(1, int(embedding_batch_size))
        self.text_fields: List[str] = list(text_fields) if text_fields else []
        self._injected_embedding_client = embedding_client
        self.strict_embeddings = strict_embeddings
        self.embedding_client: Embedding = embedding_client if embedding_client is not None else EmbeddingFactory.create_client(
            model_type=embedding_type,
            embedding_model=embedding_model,
            base_url=embedding_base_url,
        )
        self._reference_embeddings: Optional[np.ndarray] = None

    @staticmethod
    def string_fields(input_schema: dict) -> List[str]:
        """Schema fields holding text, which is what gets embedded by default."""
        return [name for name, field_type in input_schema.items() if field_type == "str"]

    @staticmethod
    def normalize(embeddings) -> np.ndarray:
        """L2-normalize rows so ``a @ b.T`` is cosine similarity."""
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.size == 0:
            raise ValueError("Embedding client returned no vectors.")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Encountered an embedding with zero norm.")
        return matrix / norms

    def build_text(
        self,
        tuple_data: dict,
        fields: Optional[Sequence[str]] = None,
        include_field_names: bool = False,
    ) -> str:
        """Flatten the configured fields of one tuple into a single string."""
        field_names = self.text_fields if fields is None else fields
        parts = []
        for name in field_names:
            if name in tuple_data:
                value = tuple_data[name]
                parts.append(f"{name}: {value}" if include_field_names else str(value))
        return " ".join(parts)

    async def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts in chunks of ``embedding_batch_size``, returning normalized rows."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        vectors: List[List[float]] = []
        for start in range(0, len(texts), self.embedding_batch_size):
            chunk = list(texts[start : start + self.embedding_batch_size])
            chunk_vectors = await self.embedding_client.get_embeddings(chunk)
            if len(chunk_vectors) != len(chunk):
                raise ValueError(
                    f"Embedding client returned {len(chunk_vectors)} vectors "
                    f"for {len(chunk)} texts."
                )
            vectors.extend(chunk_vectors)
        if self.strict_embeddings and any(
            not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(value, (bool, np.bool_))
            for vector in vectors for value in vector
        ):
            raise ValueError("Embedding components must be numeric")
        matrix = np.asarray(vectors, dtype=np.float32)
        if self.strict_embeddings and (matrix.ndim != 2 or matrix.shape[1] > 16384 or not np.isfinite(matrix).all()):
            raise ValueError("Invalid embedding dimensions or nonfinite values")
        normalized = self.normalize(matrix)
        if self.strict_embeddings and (not np.isfinite(normalized).all() or np.any(np.linalg.norm(normalized, axis=1) == 0)):
            raise ValueError("Invalid normalized embeddings")
        return normalized

    async def reference_embeddings(self, texts: Sequence[str]) -> np.ndarray:
        """Encode once and cache the fixed texts that every tuple is scored against."""
        if self._reference_embeddings is None:
            if not texts:
                raise ValueError("No reference texts configured for this operator.")
            self._reference_embeddings = await self.embed(texts)
        return self._reference_embeddings

    async def similarity_matrix(
        self,
        texts: Sequence[str],
        reference_texts: Sequence[str],
    ) -> np.ndarray:
        """Cosine similarities with shape ``(len(texts), len(reference_texts))``."""
        reference = await self.reference_embeddings(reference_texts)
        tuple_embeddings = await self.embed(texts)
        if tuple_embeddings.shape[1] != reference.shape[1]:
            raise ValueError(
                "Tuple and reference embeddings have different dimensionality "
                f"({tuple_embeddings.shape[1]} vs {reference.shape[1]})."
            )
        return tuple_embeddings @ reference.T


class BaseEmbeddingOp(EmbeddingComputeMixin, Op, ABC):
    """Master class for embedding-based operators.

    Subclasses set ``op_type`` and implement ``process``; everything about
    talking to the embedding backend comes from here. Input is pulled in
    chunks of ``embedding_batch_size`` so the encoder sees a full batch
    instead of one tuple per call.
    """

    def __init__(
        self,
        input_schema: dict,
        embedding_type: EmbeddingType = EmbeddingType.OPEN_AI,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        text_fields: Optional[Sequence[str]] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
    ):
        Op.__init__(self, enable_metrics=enable_metrics, instance_name=instance_name)
        self.input_schema = input_schema
        self.output_schema = input_schema
        self._init_embedding(
            embedding_type=embedding_type,
            embedding_model=embedding_model,
            embedding_base_url=embedding_base_url,
            embedding_batch_size=embedding_batch_size,
            text_fields=text_fields or self.string_fields(input_schema),
        )

    def _get_batching_size(self) -> int:
        return max(1, int(self.embedding_batch_size))

    def _get_tuple_batch_size(self) -> int:
        return max(1, int(self.embedding_batch_size))

    def get_output_schema(self) -> dict:
        return self.output_schema

    @property
    def reference_texts(self) -> List[str]:
        """Fixed texts each tuple is scored against; subclasses override."""
        return []

    def tuple_texts(self, tuples: Sequence[dict]) -> List[str]:
        return [self.build_text(tuple_data) for tuple_data in tuples]

    async def scores(self, tuples: Sequence[dict]) -> np.ndarray:
        """Best cosine similarity of each tuple to any reference text."""
        similarities = await self.similarity_matrix(self.tuple_texts(tuples), self.reference_texts)
        return similarities.max(axis=1)
