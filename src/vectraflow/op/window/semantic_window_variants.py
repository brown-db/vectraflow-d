"""Enum and factory for semantic window assigners.

Every variant is tumbling: one window stays open and closes on a continuity
break. The factory validates that the callables a variant needs were supplied.
"""
from enum import Enum
from typing import Any, Callable, List, Optional, Tuple, Union

from vectraflow.op.window.assigners import (
    TumblingClusteringSemanticWindow,
    TumblingEmbeddingSemanticWindow,
    TumblingLocalContextSemanticWindow,
    TumblingSemanticWindow,
    TumblingSummarySemanticWindow,
    WindowAssigner,
)
from vectraflow.op.window.jev import (
    DEFAULT_CONTINUITY_INSTRUCTION,
    TumblingJevSemanticWindow,
)


class SemanticWindowVariant(Enum):
    PAIRWISE = "pairwise"
    SUMMARY = "summary"
    CLUSTERING = "clustering"
    LOCAL_CONTEXT = "tumbling_local_context"
    EMBEDDING = "tumbling_embedding"
    JEV_WINDOW = "jev_window"


def create_semantic_window_assigner(
    variant: Union[SemanticWindowVariant, str],
    llm_scorer: Optional[Callable[[List[dict]], float]] = None,
    llm_summarizer: Optional[Callable[[List[dict]], str]] = None,
    llm_fuse: Optional[Callable[[Optional[str], dict], Tuple[bool, str]]] = None,
    embedding_fn: Optional[Callable[[str], Any]] = None,
    continuity_threshold: float = 0.5,
    max_window_size: Optional[int] = None,
    group_id: Optional[str] = None,
    context_size: int = 3,
    eps: float = 0.5,
    min_samples: int = 2,
    max_distance: float = 0.76,
    reference: str = "centroid",
    continuity_instruction: Optional[str] = None,
    jev_model_name: Optional[str] = None,
    jev_base_url: Optional[str] = None,
    text_field: str = "text",
) -> WindowAssigner:
    """Build the tumbling assigner for ``variant``.

    ``llm_scorer`` maps a list of tuples to a continuity score in [0, 1];
    ``llm_summarizer`` maps a window's tuples to a summary string;
    ``llm_fuse`` maps (previous summary or None, new tuple) to
    ``(continues, new_summary)``; ``embedding_fn`` maps text to a vector.
    """
    if isinstance(variant, str):
        variant = SemanticWindowVariant(variant)

    def need(name: str, value: Any) -> None:
        if value is None:
            raise ValueError(f"{name} is required for {variant.value}")

    if variant == SemanticWindowVariant.PAIRWISE:
        need("llm_scorer", llm_scorer)
        return TumblingSemanticWindow(
            llm_scorer=llm_scorer,
            continuity_threshold=continuity_threshold,
            max_window_size=max_window_size,
            group_id=group_id,
        )
    if variant == SemanticWindowVariant.SUMMARY:
        if llm_fuse is None and (llm_scorer is None or llm_summarizer is None):
            raise ValueError(
                "summary needs llm_fuse, or both llm_scorer and llm_summarizer"
            )
        return TumblingSummarySemanticWindow(
            llm_scorer=llm_scorer,
            llm_summarizer=llm_summarizer,
            llm_fuse=llm_fuse,
            continuity_threshold=continuity_threshold,
            max_window_size=max_window_size,
            group_id=group_id,
        )
    if variant == SemanticWindowVariant.CLUSTERING:
        need("embedding_fn", embedding_fn)
        return TumblingClusteringSemanticWindow(
            embedding_fn=embedding_fn,
            eps=eps,
            min_samples=min_samples,
            max_window_size=max_window_size,
            group_id=group_id,
        )
    if variant == SemanticWindowVariant.LOCAL_CONTEXT:
        need("llm_scorer", llm_scorer)
        return TumblingLocalContextSemanticWindow(
            llm_scorer=llm_scorer,
            continuity_threshold=continuity_threshold,
            context_size=context_size,
            max_window_size=max_window_size,
            group_id=group_id,
        )
    if variant == SemanticWindowVariant.EMBEDDING:
        need("embedding_fn", embedding_fn)
        return TumblingEmbeddingSemanticWindow(
            embedding_fn=embedding_fn,
            max_distance=max_distance,
            reference=reference,
            max_window_size=max_window_size,
            group_id=group_id,
        )
    if variant == SemanticWindowVariant.JEV_WINDOW:
        return TumblingJevSemanticWindow(
            instructions=continuity_instruction or DEFAULT_CONTINUITY_INSTRUCTION,
            threshold=continuity_threshold,
            text_field=text_field,
            model_name=jev_model_name,
            base_url=jev_base_url,
            max_window_size=max_window_size,
            group_id=group_id,
        )
    raise ValueError(f"Unknown semantic window variant: {variant}")
