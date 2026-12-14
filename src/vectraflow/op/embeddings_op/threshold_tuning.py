"""Pick embedding similarity thresholds by sweeping F1 on labeled data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


DEFAULT_EMBEDDING_THRESHOLD_GRID: Tuple[float, ...] = tuple(
    round(x, 2) for x in np.arange(0.20, 0.81, 0.05)
)


@dataclass(frozen=True)
class ThresholdSweepRow:
    threshold: float
    precision: float
    recall: float
    f1: float
    n_kept: int


@dataclass(frozen=True)
class ThresholdSweepResult:
    rows: Tuple[ThresholdSweepRow, ...]
    best_threshold: float
    best_f1: float
    best_precision: float
    best_recall: float
    best_n_kept: int

    def row_at(self, threshold: float) -> Optional[ThresholdSweepRow]:
        for row in self.rows:
            if abs(row.threshold - threshold) < 1e-9:
                return row
        return None


def binary_relevance_labels(
    records: Sequence[dict],
    *,
    topic_field: str = "topic",
    irrelevant_values: Sequence[str] = ("Misc", "Unknown"),
) -> np.ndarray:
    """Return 1 for relevant records and 0 for irrelevant ones."""
    irrelevant = {str(v) for v in irrelevant_values}
    return np.array(
        [
            0 if str(record.get(topic_field, "Unknown")) in irrelevant else 1
            for record in records
        ],
        dtype=np.int8,
    )


def metrics_at_threshold(
    scores: Sequence[float],
    y_true: Sequence[int],
    threshold: float,
) -> Tuple[float, float, float, int]:
    """Precision, recall, F1, and kept count at one cosine threshold."""
    score_arr = np.asarray(scores, dtype=np.float64)
    label_arr = np.asarray(y_true, dtype=np.int8)
    if score_arr.shape[0] != label_arr.shape[0]:
        raise ValueError(
            f"Need one score per label ({label_arr.shape[0]}), got {score_arr.shape[0]}"
        )
    y_pred = (score_arr >= threshold).astype(np.int8)
    n_kept = int(y_pred.sum())
    if n_kept == 0 and label_arr.sum() == 0:
        return 1.0, 1.0, 1.0, 0
    if n_kept == 0 or label_arr.sum() == 0:
        return (
            float(precision_score(label_arr, y_pred, zero_division=0)),
            float(recall_score(label_arr, y_pred, zero_division=0)),
            float(f1_score(label_arr, y_pred, zero_division=0)),
            n_kept,
        )
    return (
        float(precision_score(label_arr, y_pred, zero_division=0)),
        float(recall_score(label_arr, y_pred, zero_division=0)),
        float(f1_score(label_arr, y_pred, zero_division=0)),
        n_kept,
    )


def sweep_similarity_threshold(
    scores: Sequence[float],
    y_true: Sequence[int],
    thresholds: Iterable[float] = DEFAULT_EMBEDDING_THRESHOLD_GRID,
) -> ThresholdSweepResult:
    """Sweep cosine thresholds and pick the one with highest F1."""
    rows: List[ThresholdSweepRow] = []
    for threshold in thresholds:
        precision, recall, f1, n_kept = metrics_at_threshold(scores, y_true, threshold)
        rows.append(
            ThresholdSweepRow(
                threshold=float(threshold),
                precision=precision,
                recall=recall,
                f1=f1,
                n_kept=n_kept,
            )
        )
    if not rows:
        raise ValueError("Threshold grid must contain at least one value")

    best = max(
        rows,
        key=lambda row: (row.f1, row.recall, -row.threshold),
    )
    return ThresholdSweepResult(
        rows=tuple(rows),
        best_threshold=best.threshold,
        best_f1=best.f1,
        best_precision=best.precision,
        best_recall=best.recall,
        best_n_kept=best.n_kept,
    )


def apply_similarity_threshold(
    records: Sequence[dict],
    scores: Sequence[float],
    threshold: float,
) -> List[dict]:
    """Keep records whose score is at or above ``threshold``."""
    return [
        record
        for record, score in zip(records, scores)
        if float(score) >= threshold
    ]


def resolve_similarity_threshold(
    label: str,
    scores: Sequence[float],
    y_true: Sequence[int],
    *,
    fixed: Optional[float] = None,
    thresholds: Iterable[float] = DEFAULT_EMBEDDING_THRESHOLD_GRID,
) -> Tuple[float, Optional[ThresholdSweepResult]]:
    """Use ``fixed`` when given, otherwise sweep the grid and print the table."""
    if fixed is not None:
        print(f"\n{label}: using fixed threshold τ={fixed:.2f}")
        return fixed, None
    sweep = sweep_similarity_threshold(scores, y_true, thresholds)
    print_threshold_sweep(label, sweep)
    return sweep.best_threshold, sweep


def print_threshold_sweep(
    label: str,
    sweep: ThresholdSweepResult,
    *,
    chosen: Optional[float] = None,
) -> None:
    """Print a compact F1 sweep table for embedding filters."""
    chosen_threshold = sweep.best_threshold if chosen is None else chosen
    print(f"\n{label} threshold sweep (maximize F1):")
    print(f"  {'τ':>6}  {'kept':>5}  {'P':>7}  {'R':>7}  {'F1':>7}")
    print("  " + "-" * 40)
    for row in sweep.rows:
        marker = "  <-- chosen" if abs(row.threshold - chosen_threshold) < 1e-9 else ""
        print(
            f"  {row.threshold:>6.2f}  {row.n_kept:>5}  "
            f"{row.precision:>7.3f}  {row.recall:>7.3f}  {row.f1:>7.3f}{marker}"
        )
    print(
        f"  best τ={sweep.best_threshold:.2f}  "
        f"F1={sweep.best_f1:.3f}  kept={sweep.best_n_kept}"
    )
