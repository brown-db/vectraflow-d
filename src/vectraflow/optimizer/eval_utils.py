"""Shared accuracy comparison utilities for offline MOBO and online shadow execution.

Both the offline MOBO probing and the online shadow execution use the same metric:

    A_i(T) = compare_op_outputs(output_Tk, output_T1, op_name)

where output_T1 is the T=1 baseline run on the **same** input records.
T=1 is always 1.0 by definition.  T=k degrades as k grows.

This keeps the GP surrogate on a consistent scale across training and deployment.
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set

# Fields that are echoed through by all operators (input passthrough, not added by any op).
# The comparison only looks at OUTPUT-ONLY fields (i.e., fields an op actually adds).
INPUT_KEYS: frozenset = frozenset({'id', 'title', 'summary', '_source', 'stock_symbol'})

SCORE_FIELD = 'llm_score'

# A ranking operator is fully correct when its selected set contains the
# ground-truth top-N items. N matches pipeline k=3: exact top-3 set.
TOPK_MUST_HIT = 3


def topk_k_of(op: Any) -> Optional[int]:
    """The k of a top-k operator, looking through a window wrapper. None if not one."""
    for holder in (op, getattr(op, 'window_function', None)):
        if holder is None:
            continue
        k = getattr(holder, 'k', None)
        if isinstance(k, int) and k > 0:
            return k
    return None


def _selected_ids(recs: List[Dict], k: int, score_field: str = SCORE_FIELD) -> Set[str]:
    """IDs a ranking operator would emit: the k best-scoring records per window.

    A top-k operator records every tuple it scored, not just the ones it kept,
    so the selection has to be rebuilt here by re-applying the ranking within
    each (window, group) the operator ranked separately. Padding rows carry no
    score and drop out.
    """
    per_window: Dict[tuple, List[Dict]] = defaultdict(list)
    for rec in recs:
        if rec.get(score_field) is None:
            continue
        per_window[(rec.get('__window_id__'), rec.get('__group_id__'))].append(rec)

    selected: Set[str] = set()
    for items in per_window.values():
        items.sort(key=lambda r: r[score_field], reverse=True)
        selected.update(str(r.get('id', '')) for r in items[:k])
    return selected


def _ranked_ids(recs: List[Dict], score_field: str = SCORE_FIELD) -> List[str]:
    """All scored IDs, globally sorted by score descending."""
    items = [r for r in recs if r.get(score_field) is not None]
    items.sort(key=lambda r: r[score_field], reverse=True)
    return [str(r.get('id', '')) for r in items]


def _topk_must_hit_score(
    opt_recs: List[Dict],
    base_recs: List[Dict],
    k: int,
    must_hit: int = TOPK_MUST_HIT,
) -> float:
    """Credit a ranking op that picks ``must_hit`` items from the GT top tier.

    GPT-4o / 7b baselines have scores but no ``__window_id__`` / ``__group_id__``.
    Matching per window therefore looks up ``(None, None)`` in the probe's
    real windows, finds nothing, and scores 0. Compare globally.

    With a 0/1/2 rubric many articles tie at the top score, so "the" top-3 is
    an arbitrary cut among every record at that score. The target set is every
    ID whose score is at least the ``must_hit``-th highest (the whole top
    tier). The probe is perfect when its per-window top-k union contains
    ``must_hit`` of those IDs; otherwise ``hits / must_hit``.
    """
    items = [r for r in base_recs if r.get(SCORE_FIELD) is not None]
    if not items:
        return 1.0
    items.sort(key=lambda r: r[SCORE_FIELD], reverse=True)
    n = min(must_hit, k, len(items))
    cutoff = items[n - 1][SCORE_FIELD]
    need = {str(r.get('id', '')) for r in items if r[SCORE_FIELD] >= cutoff}
    if not need:
        return 1.0
    pred = _selected_ids(opt_recs, k)
    hits = sum(1 for i in need if i in pred)
    return 1.0 if hits >= n else hits / n


def _selection_f1(opt_ids: Set[str], base_ids: Set[str]) -> float:
    """F1 of a kept ID set against the baseline's.

    Recall on its own is free to be gamed: a filter that keeps every record
    scores a perfect 1.0 while doing no work at all. F1 charges for the records
    it should have dropped as well as the ones it should have kept.
    """
    true_positives = len(base_ids & opt_ids)
    if not true_positives:
        return 0.0
    precision = true_positives / len(opt_ids)
    recall = true_positives / len(base_ids)
    return 2 * precision * recall / (precision + recall)


def score_fused_stages(
    opt_recs: List[Dict],
    stages: List[tuple],
    sampled_input_ids: Optional[Set[str]] = None,
) -> float:
    """Accuracy of one fused call as the product of the stages it replaces.

    A fusion that ends in top-k used to be scored by field agreement against
    only the top-k baseline. The rows that overlap often share a passthrough
    field (sentiment) and nothing else, so every batch size scored 1.0 and
    the frontier collapsed to a single fused plan. Each stage is scored the
    way it would be alone: must-hit for top-k, field agreement for the rest.
    """
    if not stages:
        return 1.0
    acc = 1.0
    for baseline, op_name, topk_k in stages:
        if topk_k:
            acc *= _topk_must_hit_score(opt_recs, baseline, int(topk_k))
        else:
            acc *= compare_op_outputs(
                opt_recs, baseline, op_name,
                sampled_input_ids=sampled_input_ids,
            )
    return acc


def compare_op_outputs(
    opt_recs: List[Dict],
    base_recs: List[Dict],
    op_name: str,
    sampled_input_ids: Optional[Set[str]] = None,
    topk_k: Optional[int] = None,
    selects_records: bool = False,
) -> float:
    """Accuracy of opt_recs relative to base_recs (T=1 baseline).

    filter          →  F1 of the kept set against the baseline's.
    topk            →  1.0 when the IDs the operator would emit (per-window
                       top-k, unioned) contain ``TOPK_MUST_HIT`` items from
                       the GT top-score tier (every record at least as high
                       as the 3rd-highest score, so 0/1/2 ties are not an
                       arbitrary 3-ID cut). Partial credit is hits / 3.
    everything else →  field agreement: fraction of ID-matched records where
                       all output-only fields (excluding INPUT_KEYS) agree.
                       Comparing on common keys only lets fused ops be evaluated
                       on only the fields they actually annotate.

    Set ``selects_records`` for a fused group that contains a filter. Field
    agreement alone skips baseline records the group never emitted, which would
    let such a group drop everything and still score 1.0; the score becomes
    selection F1 times agreement over the records it did emit. It stays off for
    a group of purely annotating ops, whose missing records are the upstream
    filter's doing and must not be charged twice.

    When ``sampled_input_ids`` is provided, the baseline is restricted to only
    records whose IDs are in the sampled input.  This prevents selection
    operators (filter/topk) from being penalised by a denominator that includes
    records the probe never saw.

    ``topk_k`` is the operator's k, needed to rebuild the selection. Without it
    a top-k operator falls back to score agreement.

    Returns 1.0 when base_recs is empty (nothing to compare against).
    """
    if sampled_input_ids is not None:
        base_recs = [r for r in base_recs if str(r.get('id', '')) in sampled_input_ids]

    base_ids = {str(r.get('id', '')) for r in base_recs}
    if not base_ids:
        return 1.0

    if 'topk' in op_name and topk_k:
        return _topk_must_hit_score(opt_recs, base_recs, topk_k)

    opt_ids = {str(r.get('id', '')) for r in opt_recs}
    if sampled_input_ids is not None:
        # Tuple-batch padding can emit rows the probe never sampled. They are
        # not records the operator wrongly kept, so they must not cost precision.
        opt_ids &= sampled_input_ids

    if 'filter' in op_name:
        return _selection_f1(opt_ids, base_ids)

    opt_by_id = {str(r.get('id', '')): r for r in opt_recs}
    matches = comparable = 0
    for base_rec in base_recs:
        sid = str(base_rec.get('id', ''))
        orec = opt_by_id.get(sid)
        if orec is None:
            continue
        comparable += 1
        base_out = _output_fields(base_rec)
        opt_out = _output_fields(orec)
        common = set(base_out) & set(opt_out)
        if common and all(base_out[k] == opt_out[k] for k in common):
            matches += 1
    agreement = matches / comparable if comparable > 0 else 1.0

    if selects_records:
        return _selection_f1(opt_ids, base_ids) * agreement
    return agreement


def _output_fields(rec: Dict) -> Dict:
    """The fields an operator actually produced, dropping passthrough and internals."""
    return {
        k: v for k, v in rec.items()
        if k not in INPUT_KEYS and not k.startswith('__')
    }
