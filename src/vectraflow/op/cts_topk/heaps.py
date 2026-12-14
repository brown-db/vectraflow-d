"""Per-prompt heaps and the embedding router shared with continuous filters."""

import heapq
from typing import Dict, List, Optional, Sequence, Tuple

HeapEntry = Tuple[float, int, dict]

def parse_holding_scores(text: str, values: Sequence[str]) -> Dict[str, float]:
    """Parse ``TICKER:SCORE`` lines (or ``NONE``) into a score per holding."""
    scores = {value: 0.0 for value in values}
    if text is None:
        return scores
    body = str(text).strip()
    if not body or body.upper() == "NONE":
        return scores
    aliases = {value.upper(): value for value in values}
    for raw_line in body.replace(",", "\n").splitlines():
        line = raw_line.strip().strip("`").strip("-").strip()
        if ":" not in line:
            continue
        ticker, _, rest = line.partition(":")
        key = aliases.get(ticker.strip().upper())
        if key is None:
            continue
        token = rest.strip().split()[0] if rest.strip() else ""
        try:
            scores[key] = float(token)
        except ValueError:
            continue
    return scores


def route_prompt_indices(
    similarities: Sequence[float],
    values: Sequence[str],
    *,
    entity: Optional[str] = None,
    threshold: float = 0.35,
    margin: float = 0.0,
    top_m: int = 1,
    always_route_entity: bool = True,
    mode: str = "topm",
) -> List[int]:
    """Pick stored-prompt indexes an article should be LLM-scored against.

    Modes (do not mix threshold and top-m unless ``mode="hybrid"``):

    - ``threshold``: route every holding with cosine >= ``threshold``
    - ``topm``: route the ``top_m`` nearest holdings (default 1). Threshold unused.
    - ``hybrid``: union of threshold, optional margin around the best match, and top-m
    """
    if len(similarities) != len(values):
        raise ValueError(
            f"Need one similarity per value ({len(values)}), got {len(similarities)}"
        )
    if not values:
        return []
    policy = str(mode).strip().lower()
    if policy not in {"threshold", "topm", "hybrid"}:
        raise ValueError(f"Unknown routing mode '{mode}'")

    routed: set[int] = set()
    aliases = {str(value).upper(): i for i, value in enumerate(values)}
    if always_route_entity and entity is not None:
        entity_idx = aliases.get(str(entity).strip().upper())
        if entity_idx is not None:
            routed.add(entity_idx)

    scores = [float(score) for score in similarities]
    use_threshold = policy in {"threshold", "hybrid"}
    use_topm = policy in {"topm", "hybrid"}
    effective_top_m = max(1, top_m) if policy == "topm" else top_m

    if use_threshold:
        for i, score in enumerate(scores):
            if score >= threshold:
                routed.add(i)
        if policy == "hybrid" and margin > 0:
            best = max(scores)
            for i, score in enumerate(scores):
                if score >= best - margin:
                    routed.add(i)

    if use_topm and effective_top_m > 0:
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        routed.update(ranked[: min(effective_top_m, len(ranked))])
    return sorted(routed)


class PromptMinHeaps:
    """Size-k min-heap per stored prompt.

    ``heapq`` is a min-heap. For ``reverse=True`` (higher scores better) the
    stored key is the score itself, so the root is the worst of the current
    top-k and a new tuple is admitted when its score exceeds that minimum.
    """

    def __init__(self, k: int, n_prompts: int, reverse: bool = True):
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k = k
        self.reverse = reverse
        self.n_prompts = n_prompts
        self.counter = 0
        self.heaps: List[List[HeapEntry]] = [[] for _ in range(n_prompts)]

    def reset(self) -> None:
        self.counter = 0
        self.heaps = [[] for _ in range(self.n_prompts)]

    def _heap_key(self, score: float) -> float:
        # Worse items get smaller keys so they sit at the root and are evicted.
        # Higher-is-better: key is the score, root is the minimum of the top-k.
        # Lower-is-better: key is -score, root is the maximum of the bottom-k.
        return score if self.reverse else -score

    def admit(self, prompt_index: int, score: float, tuple_data: dict) -> bool:
        """Push ``tuple_data`` onto heap ``prompt_index`` if it belongs in the top-k."""
        heap = self.heaps[prompt_index]
        key = self._heap_key(float(score))
        self.counter += 1
        entry: HeapEntry = (key, self.counter, tuple_data)
        if len(heap) < self.k:
            heapq.heappush(heap, entry)
            return True
        if key > heap[0][0]:
            heapq.heapreplace(heap, entry)
            return True
        return False

    def ranked(self) -> List[List[Tuple[float, dict]]]:
        """Per-prompt contents, best first, as ``(original_score, tuple)``."""
        ranked: List[List[Tuple[float, dict]]] = []
        for heap in self.heaps:
            items = []
            for key, _, tuple_data in heap:
                score = key if self.reverse else -key
                items.append((score, tuple_data))
            items.sort(key=lambda item: item[0], reverse=self.reverse)
            ranked.append(items)
        return ranked


def collect_prompt_heap_results(
    heaps: PromptMinHeaps,
    values: Sequence[str],
    eval_records: Sequence[dict],
    output_schema: dict,
    score_field: str,
    window_id: Optional[str] = None,
) -> Tuple[List[dict], List[dict]]:
    """Emit heap contents per prompt (padded to k) and the full score log."""
    output: List[dict] = []
    evaluation_records: List[dict] = []

    for record in eval_records:
        tagged = dict(record)
        if window_id is not None:
            tagged["__window_id__"] = window_id
        evaluation_records.append(tagged)

    for prompt_index, items in enumerate(heaps.ranked()):
        value = values[prompt_index] if prompt_index < len(values) else f"prompt_{prompt_index}"
        for score, tuple_data in items:
            clean = dict(tuple_data)
            clean.pop("__group_id__", None)
            clean[score_field] = score
            clean["matched_value"] = value
            if window_id is not None:
                clean["__window_id__"] = window_id
            output.append(clean)

        for _ in range(heaps.k - len(items)):
            empty = {field: None for field in output_schema.keys()}
            empty[score_field] = None
            empty["matched_value"] = value
            output.append(empty)
            evaluation_records.append(empty)

    return output, evaluation_records
