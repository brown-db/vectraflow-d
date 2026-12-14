"""Continuous top-k: a size-k heap per stored prompt.

Scorers are an LLM, an embedding, or Jev. A cheaper model can also choose
which (tuple, prompt) pairs the scorer sees:

* ``CtsTopKOp`` — LLM scores every pair
* ``EmbeddingCtsTopKOp`` — cosine scores every pair
* ``CtsJevTopKOp`` — Jev P(yes) scores every pair
* ``RoutedCtsTopKOp`` — embedding router, then the LLM
* ``RoutedCtsJevTopKOp`` — embedding router, then Jev
* ``JevGatedCtsTopKOp`` — Jev gate, then the LLM
"""

from vectraflow.op.cts_topk.embedding import EmbeddingCtsTopKOp
from vectraflow.op.cts_topk.heaps import (
    PromptMinHeaps,
    collect_prompt_heap_results,
    parse_holding_scores,
    route_prompt_indices,
)
from vectraflow.op.cts_topk.jev import CtsJevTopKOp
from vectraflow.op.cts_topk.jev_gated import JevGatedCtsTopKOp
from vectraflow.op.cts_topk.llm import CtsTopKOp
from vectraflow.op.cts_topk.routed_jev import RoutedCtsJevTopKOp
from vectraflow.op.cts_topk.routed_llm import RoutedCtsTopKOp

__all__ = [
    "CtsJevTopKOp",
    "CtsTopKOp",
    "EmbeddingCtsTopKOp",
    "JevGatedCtsTopKOp",
    "PromptMinHeaps",
    "RoutedCtsJevTopKOp",
    "RoutedCtsTopKOp",
    "collect_prompt_heap_results",
    "parse_holding_scores",
    "route_prompt_indices",
]
