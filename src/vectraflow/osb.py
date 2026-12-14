"""
Online Similarity-aware Batching (OSB)

Clusters a window of T tuples by semantic similarity before dispatching to the
LLM, so each LLM call receives a coherent sub-group instead of a random mix.

Algorithm (per window of T tuples):
  1. Embed all T tuples with a lightweight sentence-transformer.
  2. Compute pairwise cosine distances within the window.
  3. Set tau = percentile(distances, tau_percentile * 100).
  4. AgglomerativeClustering(complete linkage, distance_threshold=tau) -> auto-k.
  5. Merge clusters smaller than min_cluster_size into nearest neighbour.
  6. Return list of index groups (each group becomes one LLM call).
"""

from typing import Dict, List, Optional

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering

from vectraflow.constants import (
    DEFAULT_OSB_MIN_CLUSTER_SIZE,
    DEFAULT_OSB_TAU_PERCENTILE,
)


class OSBatcher:
    """Stateless helper that embeds + clusters a window of input dicts."""

    _embed_model = None

    @classmethod
    def _get_embed_model(cls):
        if cls._embed_model is None:
            from sentence_transformers import SentenceTransformer
            cls._embed_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        return cls._embed_model

    @classmethod
    def embed_inputs(
        cls,
        inputs: List[Dict],
        input_schema: Dict,
    ) -> np.ndarray:
        """Return (N, D) float32 embeddings for *inputs* using *input_schema* keys."""
        texts: List[str] = []
        for inp in inputs:
            parts = [str(inp.get(key, "")) for key in input_schema if inp.get(key)]
            texts.append(" ".join(parts).strip() or " ")
        model = cls._get_embed_model()
        emb = model.encode(texts, show_progress_bar=False, batch_size=64)
        return np.asarray(emb, dtype=np.float32)

    @classmethod
    def cluster_inputs(
        cls,
        inputs: List[Dict],
        input_schema: Dict,
        tau_percentile: float = DEFAULT_OSB_TAU_PERCENTILE,
        min_cluster_size: int = DEFAULT_OSB_MIN_CLUSTER_SIZE,
    ) -> List[List[int]]:
        """Cluster *inputs* and return groups of local indices.

        Each group covers a disjoint subset; their union equals range(len(inputs)).
        """
        T = len(inputs)
        if T <= 1:
            return [list(range(T))]

        embeddings = cls.embed_inputs(inputs, input_schema)
        return cls.cluster_embeddings(embeddings, tau_percentile, min_cluster_size)

    @classmethod
    def cluster_embeddings(
        cls,
        embeddings: np.ndarray,
        tau_percentile: float = DEFAULT_OSB_TAU_PERCENTILE,
        min_cluster_size: int = DEFAULT_OSB_MIN_CLUSTER_SIZE,
    ) -> List[List[int]]:
        """Cluster pre-computed embeddings and return groups of local indices."""
        T = len(embeddings)
        if T <= 1:
            return [list(range(T))]

        dists = pdist(embeddings, metric="cosine")
        tau = float(np.percentile(dists, tau_percentile * 100))
        tau = max(tau, 1e-6)

        agg = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=tau,
            linkage="complete",
            metric="cosine",
        )
        labels = agg.fit_predict(embeddings)

        n_clusters = int(labels.max()) + 1
        groups: List[List[int]] = [[] for _ in range(n_clusters)]
        for i, lbl in enumerate(labels):
            groups[lbl].append(i)
        groups = [g for g in groups if g]

        if T >= min_cluster_size:
            groups = cls._merge_small_clusters(groups, embeddings, min_cluster_size)

        return groups

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_small_clusters(
        groups: List[List[int]],
        embeddings: np.ndarray,
        min_size: int,
    ) -> List[List[int]]:
        """Merge under-sized clusters into nearest neighbour by centroid cosine distance."""
        groups = [list(g) for g in groups]
        while len(groups) > 1:
            small_idx = min(
                (i for i, g in enumerate(groups) if len(g) < min_size),
                key=lambda i: len(groups[i]),
                default=None,
            )
            if small_idx is None:
                break

            small_centroid = embeddings[groups[small_idx]].mean(axis=0)
            norm_s = np.linalg.norm(small_centroid) + 1e-9

            best_dist, best_idx = float("inf"), -1
            for i, g in enumerate(groups):
                if i == small_idx:
                    continue
                centroid = embeddings[g].mean(axis=0)
                dist = 1.0 - np.dot(small_centroid, centroid) / (
                    norm_s * (np.linalg.norm(centroid) + 1e-9)
                )
                if dist < best_dist:
                    best_dist, best_idx = dist, i

            groups[best_idx].extend(groups.pop(small_idx))

        return groups
