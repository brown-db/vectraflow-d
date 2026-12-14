"""
Windowing: assigners decide the windows, window functions decide what a window
computes, and :class:`~vectraflow.op.window.windowed_op.WindowedOp` drives
the two.

The operators are not re-exported here because they import
:mod:`vectraflow.op.op`, which imports this package for :class:`WindowAssigner`;
import them from their own modules instead.
"""

from vectraflow.op.window.assigners import (
    Window,
    WindowAssigner,
    CountWindow,
    TimeWindow,
    TumblingSemanticWindow,
    TumblingLocalContextSemanticWindow,
    TumblingSummarySemanticWindow,
    TumblingClusteringSemanticWindow,
    TumblingEmbeddingSemanticWindow,
    CategorySemanticWindow,
    merge_keywords,
    split_keywords,
)

from vectraflow.op.window.functions import (
    WindowFunction,
    LLMAggWindowFunction,
    SumWindowFunction,
    CountWindowFunction,
    AverageWindowFunction,
)

from vectraflow.op.window.semantic_window_variants import SemanticWindowVariant, create_semantic_window_assigner

__all__ = [
    # Window types and assigners
    'Window',
    'WindowAssigner',
    'CountWindow',
    'TimeWindow',

    # Tumbling semantic assigners (one window open at a time)
    'TumblingSemanticWindow',
    'TumblingLocalContextSemanticWindow',
    'TumblingSummarySemanticWindow',
    'TumblingClusteringSemanticWindow',
    'TumblingEmbeddingSemanticWindow',
    'CategorySemanticWindow',
    'merge_keywords',
    'split_keywords',

    # Window functions
    'WindowFunction',
    'LLMAggWindowFunction',
    'SumWindowFunction',
    'CountWindowFunction',
    'AverageWindowFunction',
    
    # Semantic window variants
    'SemanticWindowVariant',
    'create_semantic_window_assigner',
]
