"""
Window assigners for VectraFlow.

An assigner decides which window each tuple belongs to and when a window is
complete. The split mirrors Flink's ``WindowAssigner`` + ``Trigger``:

* :meth:`WindowAssigner.assign_windows` places a tuple into its window(s).
* :meth:`WindowAssigner.get_windows` returns windows that have just completed.
  Each completed window is returned **exactly once**, so a downstream operator
  never re-processes a window (and never has to keep a growing "already seen"
  set to notice that it did).
* :meth:`WindowAssigner.get_all_windows` exposes windows that are still open, so
  operators can do incremental work (e.g. LLM scoring) before a window closes.

Count and time windows have boundaries that are known up front. The semantic
assigners derive boundaries from content, so a window's extent is only known once
the following tuples arrive; they close windows on a continuity break, on a size
limit, or on an idle timeout rather than at a fixed ``end``.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from itertools import count
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity


_window_id_seq = count(1)


def _next_window_id() -> str:
    return f"w{next(_window_id_seq)}"


@dataclass(eq=False)
class Window:
    """A window of data.

    ``window_id`` is the window's identity. It is assigned once and never changes
    as tuples are added, which is what lets operators key per-window state on it.
    Identity deliberately does not depend on the window's contents: two distinct
    windows can legitimately start with the same tuple, and a content-derived key
    would silently merge them.
    """

    start: float  # Window start (time or count)
    end: float    # Window end (time or count)
    tuples: List[dict]  # Tuples in this window
    window_id: str = field(default_factory=_next_window_id)
    # Time this window last accepted a tuple; None until it accepts one.
    last_accessed: Optional[float] = None

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Window) and self.window_id == other.window_id

    def __hash__(self) -> int:
        return hash(self.window_id)


class WindowAssigner(ABC):
    """Base class for window assignment strategies."""

    @abstractmethod
    def assign_windows(self, tuple_data: dict, tuple_index: int, current_time: float) -> List[Window]:
        """Assign a tuple to its windows and return the windows it joined."""

    @abstractmethod
    def get_windows(self, tuple_index: int, current_time: float) -> List[Window]:
        """Return windows completed since the last call, each exactly once.

        ``current_time == float('inf')`` means end of stream: every window that
        is still open is closed and returned.
        """

    @abstractmethod
    def get_all_windows(self) -> List[Window]:
        """Return the windows that are still open, for incremental processing."""

    @abstractmethod
    def clone(self) -> "WindowAssigner":
        """Return a fresh assigner with the same configuration and no state."""


class _EmittingAssigner(WindowAssigner):
    """Emission bookkeeping shared by every assigner.

    A window is closed at most once and handed to the operator at most once, so
    assigners cannot disagree about whether ``get_windows`` drains its queue.
    """

    def __init__(self) -> None:
        self._pending: List[Window] = []
        self._closed_ids: Set[str] = set()

    def _close(self, window: Window, end_time: Optional[float] = None) -> bool:
        """Queue ``window`` for emission; return False if it was already closed.

        ``end_time`` is only passed by assigners whose boundaries are discovered
        at runtime. Count and time windows already carry a meaningful ``end`` and
        must not have it overwritten with a clock value.
        """
        if not window.tuples or window.window_id in self._closed_ids:
            return False
        self._closed_ids.add(window.window_id)
        if end_time is not None:
            window.end = end_time
        self._pending.append(window)
        return True

    def _drain(self) -> List[Window]:
        ready, self._pending = self._pending, []
        return ready


class CountWindow(_EmittingAssigner):
    """Count-based windowing strategy.

    Windows are tumbling when ``slide_size`` is omitted and sliding otherwise.
    With ``group_id`` set, counting restarts per group value so each group gets
    its own independent windows.
    """

    def __init__(self, window_size: int, slide_size: Optional[int] = None, group_id: Optional[str] = None):
        super().__init__()
        self.window_size = window_size
        # If slide_size not specified, create tumbling window
        self.slide_size = slide_size if slide_size else window_size
        self.group_id = group_id

        if self.group_id:
            self.windows: Dict[str, List[Window]] = {}  # group_value -> List[Window]
            self.total_tuples: Dict[str, int] = {}  # group_value -> count
        else:
            self.windows: List[Window] = []
            self.total_tuples = 0

    def _group_key(self, tuple_data: dict) -> Optional[str]:
        if not self.group_id:
            return None
        return str(tuple_data.get(self.group_id, "default"))

    def _windows_of(self, group: Optional[str]) -> List[Window]:
        if group is None:
            return self.windows
        return self.windows.setdefault(group, [])

    def assign_windows(self, tuple_data: dict, tuple_index: int, current_time: float) -> List[Window]:
        """Assign a tuple to every count window whose index range covers it."""
        group = self._group_key(tuple_data)

        if group is None:
            self.total_tuples += 1
            index = tuple_index
        else:
            self.total_tuples[group] = self.total_tuples.get(group, 0) + 1
            # Index within the group, so groups window independently.
            index = self.total_tuples[group] - 1

        windows = self._windows_of(group)
        assigned = []

        # Walk back from the newest window start to pick up every sliding window
        # whose range still covers this index.
        window_start = (index // self.slide_size) * self.slide_size
        while window_start >= 0 and window_start + self.window_size > index:
            window = next((w for w in windows if w.start == window_start), None)
            if window is None:
                window = Window(window_start, window_start + self.window_size, [])
                windows.append(window)

            window.tuples.append(tuple_data)
            window.last_accessed = current_time
            assigned.append(window)
            window_start -= self.slide_size

        return assigned

    def get_windows(self, tuple_index: int, current_time: float) -> List[Window]:
        """Return windows that have received all the tuples they can hold."""
        if self.group_id:
            groups = list(self.windows)
        else:
            groups = [None]

        end_of_stream = current_time == float("inf")

        for group in groups:
            windows = self._windows_of(group)
            still_open = []
            filled = self._filled_count(group)

            for window in sorted(windows, key=lambda w: w.start):
                # A window is complete once enough tuples exist to fill it.
                #
                # At end of stream a grouped assigner also flushes its partial
                # trailing window, while an ungrouped one discards it. That
                # asymmetry is long-standing behaviour that existing tests and
                # experiment baselines depend on, so it is preserved here rather
                # than quietly changing every recorded result.
                complete = filled >= window.end or (end_of_stream and self.group_id and window.tuples)
                if complete:
                    self._close(window)
                else:
                    still_open.append(window)

            windows[:] = still_open

        return self._drain()

    def _filled_count(self, group: Optional[str]) -> int:
        return self.total_tuples if group is None else self.total_tuples.get(group, 0)

    def get_all_windows(self) -> List[Window]:
        if not self.group_id:
            return list(self.windows)
        return [w for windows in self.windows.values() for w in windows]

    def clone(self) -> "CountWindow":
        return CountWindow(
            window_size=self.window_size,
            slide_size=self.slide_size,
            group_id=self.group_id,
        )


class TimeWindow(_EmittingAssigner):
    """Time-based window that groups tuples by (possibly overlapping) intervals."""

    def __init__(self, window_size: float, slide_size: float):
        """
        Args:
            window_size: Size of window in seconds
            slide_size: Slide interval in seconds
        """
        super().__init__()
        self.window_size = window_size
        self.slide_size = slide_size
        self.windows: List[Window] = []  # Active windows
        self.completed_windows: List[Window] = []  # History, for inspection
        self.min_timestamp = float("inf")

    def assign_windows(self, tuple_data: dict, tuple_index: int, current_time: float) -> List[Window]:
        timestamp = tuple_data.get("timestamp", current_time)
        self.min_timestamp = min(self.min_timestamp, timestamp)

        assigned = []
        earliest_start = self.min_timestamp - (self.min_timestamp % self.slide_size)
        latest_start = timestamp - (timestamp % self.slide_size)

        window_start = earliest_start
        while window_start <= latest_start:
            if window_start + self.window_size > timestamp and window_start >= 0:
                window = next((w for w in self.windows if w.start == window_start), None)
                if window is None:
                    window = Window(window_start, window_start + self.window_size, [])
                    self.windows.append(window)

                window.tuples.append(tuple_data)
                window.last_accessed = timestamp
                assigned.append(window)

            window_start += self.slide_size

        return sorted(assigned, key=lambda w: w.start)

    def get_windows(self, tuple_index: int, current_time: float) -> List[Window]:
        """Return windows whose interval has elapsed."""
        still_open = []
        for window in sorted(self.windows, key=lambda w: w.start):
            if current_time >= window.end:
                if self._close(window):
                    self.completed_windows.append(window)
            else:
                still_open.append(window)

        self.windows = still_open
        return self._drain()

    def get_all_windows(self) -> List[Window]:
        return list(self.windows)

    def clone(self) -> "TimeWindow":
        return TimeWindow(window_size=self.window_size, slide_size=self.slide_size)


class _SequentialSemanticWindow(_EmittingAssigner):
    """One open window at a time, closed when the stream stops being continuous.

    This is the tumbling family: windows never overlap, so a tuple either extends
    the window that is open or starts the next one. Subclasses decide what
    "continuous" means.
    """

    def __init__(self, max_window_size: Optional[int] = None, group_id: Optional[str] = None):
        super().__init__()
        self.max_window_size = max_window_size
        self.group_id = group_id

        # Public state keeps its historical shape: plain attributes when there is
        # no grouping, one entry per group value otherwise.
        if group_id:
            self.current_windows: Dict[str, Window] = {}
            self.completed_windows: Dict[str, List[Window]] = {}
        else:
            self.current_window: Optional[Window] = None
            self.completed_windows: List[Window] = []

        self.total_tuples = 0

    # --- grouping helpers -------------------------------------------------

    def _group_key(self, tuple_data: dict) -> Optional[str]:
        if not self.group_id:
            return None
        return str(tuple_data.get(self.group_id, "default"))

    def _groups(self) -> List[Optional[str]]:
        return list(self.current_windows) if self.group_id else [None]

    def _current(self, group: Optional[str]) -> Optional[Window]:
        return self.current_windows.get(group) if self.group_id else self.current_window

    def _set_current(self, group: Optional[str], window: Optional[Window]) -> None:
        if not self.group_id:
            self.current_window = window
        elif window is None:
            self.current_windows.pop(group, None)
        else:
            self.current_windows[group] = window

    def _history(self, group: Optional[str]) -> List[Window]:
        if group is None:
            return self.completed_windows
        return self.completed_windows.setdefault(group, [])

    # --- windowing --------------------------------------------------------

    def assign_windows(self, tuple_data: dict, tuple_index: int, current_time: float) -> List[Window]:
        group = self._group_key(tuple_data)
        window = self._current(group)
        return self._assign_tuple(
            tuple_data, current_time, group, window,
            window is not None and self._should_close(window, tuple_data),
        )

    def _assign_tuple(self, tuple_data, current_time, group, window, should_close):
        """Commit an assignment after its synchronous or async decision completes."""
        self.total_tuples += 1
        if window is not None and should_close:
            self._complete(window, group, current_time)
            window = None

        if window is None:
            window = Window(start=current_time, end=float("inf"), tuples=[])
            self._set_current(group, window)

        window.tuples.append(tuple_data)
        window.last_accessed = current_time
        self._on_tuple_added(window, tuple_data)
        return [window]

    def _should_close(self, window: Window, tuple_data: dict) -> bool:
        if not window.tuples:
            return False
        if self.max_window_size is not None and len(window.tuples) >= self.max_window_size:
            return True
        return not self._continues(window, tuple_data)

    def _complete(self, window: Window, group: Optional[str], end_time: float) -> None:
        if not self._close(window, end_time):
            return
        self._history(group).append(window)
        self._set_current(group, None)
        self._on_window_closed(window)

    def get_windows(self, tuple_index: int, current_time: float) -> List[Window]:
        if current_time == float("inf"):
            for group in self._groups():
                window = self._current(group)
                if window is not None:
                    self._complete(window, group, current_time)
        return self._drain()

    def get_all_windows(self) -> List[Window]:
        return [w for w in (self._current(g) for g in self._groups()) if w is not None]

    # --- subclass hooks ---------------------------------------------------

    @abstractmethod
    def _continues(self, window: Window, tuple_data: dict) -> bool:
        """Whether ``tuple_data`` belongs to the same semantic window."""

    def _on_tuple_added(self, window: Window, tuple_data: dict) -> None:
        """Update any per-window state after a tuple is appended."""

    def _on_window_closed(self, window: Window) -> None:
        """Release any per-window state once a window is done."""


class TumblingSemanticWindow(_SequentialSemanticWindow):
    """LLM-based semantic windowing that compares each tuple with the previous one."""

    def __init__(self,
                 llm_scorer: Callable[[List[dict]], float],
                 continuity_threshold: float = 0.5,
                 max_window_size: Optional[int] = None,
                 group_id: Optional[str] = None):
        """
        Args:
            llm_scorer: Function that returns continuity score (0-1) for a window
            continuity_threshold: Score below which starts new window (default 0.5)
            max_window_size: Optional max tuples per window (None=unlimited)
            group_id: Optional field name to group by (e.g., "company")
        """
        super().__init__(max_window_size=max_window_size, group_id=group_id)
        self.llm_scorer = llm_scorer
        self.continuity_threshold = continuity_threshold

    def _continues(self, window: Window, tuple_data: dict) -> bool:
        score = self.llm_scorer([window.tuples[-1], tuple_data])
        return score >= self.continuity_threshold

    def clone(self) -> "TumblingSemanticWindow":
        return TumblingSemanticWindow(
            llm_scorer=self.llm_scorer,
            continuity_threshold=self.continuity_threshold,
            max_window_size=self.max_window_size,
            group_id=self.group_id,
        )


class TumblingLocalContextSemanticWindow(_SequentialSemanticWindow):
    """Tumbling semantic windowing that scores each tuple against the last ``m``
    stream predecessors jointly in one call.

    The lookback is a fixed window of already-seen raw tuples, not a running
    summary, so every score can be issued up front and parallelized like
    :class:`TumblingSemanticWindow`. ``context_size=1`` is pairwise.
    """

    def __init__(self,
                 llm_scorer: Callable[[List[dict]], float],
                 continuity_threshold: float = 0.5,
                 context_size: int = 3,
                 max_window_size: Optional[int] = None,
                 group_id: Optional[str] = None):
        if context_size < 1:
            raise ValueError("context_size must be >= 1")
        super().__init__(max_window_size=max_window_size, group_id=group_id)
        self.llm_scorer = llm_scorer
        self.continuity_threshold = continuity_threshold
        self.context_size = context_size
        self._recent_by_group: Dict[Optional[str], List[dict]] = {}

    def _recent_of(self, group: Optional[str]) -> List[dict]:
        return self._recent_by_group.setdefault(group, [])

    def _continues(self, window: Window, tuple_data: dict) -> bool:
        context = self._recent_of(self._group_key(tuple_data))[-self.context_size:]
        if not context:
            return True
        score = self.llm_scorer(context + [tuple_data])
        return score >= self.continuity_threshold

    def _on_tuple_added(self, window: Window, tuple_data: dict) -> None:
        recent = self._recent_of(self._group_key(tuple_data))
        recent.append(tuple_data)
        overflow = len(recent) - self.context_size
        if overflow > 0:
            del recent[:overflow]

    def clone(self) -> "TumblingLocalContextSemanticWindow":
        return TumblingLocalContextSemanticWindow(
            llm_scorer=self.llm_scorer,
            continuity_threshold=self.continuity_threshold,
            context_size=self.context_size,
            max_window_size=self.max_window_size,
            group_id=self.group_id,
        )


def split_keywords(text: str) -> List[str]:
    return [p.strip() for p in str(text).replace(";", ",").split(",") if p.strip()]


def merge_keywords(
    old_keywords: str,
    proposed: str,
    *,
    max_new: int = 2,
    max_total: int = 8,
) -> str:
    """Keep every existing keyword and append at most ``max_new`` unseen ones.

    This is the summary policy for a window that stays open: the core keywords
    that defined the window are never rewritten, so later tuples cannot drift it.
    """
    old_list = split_keywords(old_keywords)
    seen = {" ".join(k.lower().split()) for k in old_list}
    added: List[str] = []
    for keyword in split_keywords(proposed):
        key = " ".join(keyword.lower().split())
        if key in seen:
            continue
        added.append(keyword)
        seen.add(key)
        if len(added) >= max_new:
            break
    room = max(0, max_total - len(old_list))
    return ", ".join(old_list + added[:room])


class TumblingSummarySemanticWindow(_SequentialSemanticWindow):
    """Tumbling semantic windowing that compares each tuple with a running summary.

    Prefer ``llm_fuse``: one incremental call that returns (continues, summary)
    from the previous keyword set plus the new tweet. ``llm_scorer`` +
    ``llm_summarizer`` remain as the two-call fallback.
    """

    def __init__(self,
                 llm_scorer: Optional[Callable[[List[dict]], float]] = None,
                 llm_summarizer: Optional[Callable[[List[dict]], str]] = None,
                 llm_fuse: Optional[Callable[[Optional[str], dict], Tuple[bool, str]]] = None,
                 continuity_threshold: float = 0.5,
                 max_window_size: Optional[int] = None,
                 group_id: Optional[str] = None):
        """
        Args:
            llm_scorer: Continuity score between summary and new tuple (fallback)
            llm_summarizer: Full-window summarizer (fallback)
            llm_fuse: Incremental (old_summary, new_tuple) -> (continues, summary)
            continuity_threshold: Used only by the scorer fallback
            max_window_size: Optional max tuples per window
        """
        if llm_fuse is None and (llm_scorer is None or llm_summarizer is None):
            raise ValueError(
                "TumblingSummarySemanticWindow requires llm_fuse or "
                "both llm_scorer and llm_summarizer"
            )
        super().__init__(max_window_size=max_window_size, group_id=group_id)
        self.llm_scorer = llm_scorer
        self.llm_summarizer = llm_summarizer
        self.llm_fuse = llm_fuse
        self.continuity_threshold = continuity_threshold
        self.window_summaries: Dict[str, str] = {}
        self._pending_summary: Optional[str] = None

    def _continues(self, window: Window, tuple_data: dict) -> bool:
        if self.llm_fuse is not None:
            summary = self.window_summaries.get(window.window_id)
            if summary is None:
                summary = self._seed_summary(window)
            continues, new_summary = self.llm_fuse(summary, tuple_data)
            self._pending_summary = new_summary
            return continues

        summary = self.window_summaries.get(window.window_id)
        if summary is None:
            summary = self.window_summaries[window.window_id] = self.llm_summarizer(window.tuples)
        score = self.llm_scorer([{"text": summary}, tuple_data])
        return score >= self.continuity_threshold

    def _seed_summary(self, window: Window) -> str:
        if self.llm_summarizer is not None:
            summary = self.llm_summarizer(window.tuples)
        else:
            _, summary = self.llm_fuse(None, window.tuples[0])
        self.window_summaries[window.window_id] = summary
        return summary

    def _on_tuple_added(self, window: Window, tuple_data: dict) -> None:
        if self.llm_fuse is not None:
            if self._pending_summary is not None:
                self.window_summaries[window.window_id] = self._pending_summary
                self._pending_summary = None
            elif window.window_id not in self.window_summaries:
                _, summary = self.llm_fuse(None, tuple_data)
                self.window_summaries[window.window_id] = summary
            return
        self.window_summaries[window.window_id] = self.llm_summarizer(window.tuples)

    def _on_window_closed(self, window: Window) -> None:
        self.window_summaries.pop(window.window_id, None)

    def clone(self) -> "TumblingSummarySemanticWindow":
        return TumblingSummarySemanticWindow(
            llm_scorer=self.llm_scorer,
            llm_summarizer=self.llm_summarizer,
            llm_fuse=self.llm_fuse,
            continuity_threshold=self.continuity_threshold,
            max_window_size=self.max_window_size,
            group_id=self.group_id,
        )


class TumblingClusteringSemanticWindow(_SequentialSemanticWindow):
    """Tumbling semantic windowing that clusters embeddings with DBSCAN."""

    def __init__(self,
                 embedding_fn: Callable[[str], np.ndarray],
                 eps: float = 0.5,
                 min_samples: int = 2,
                 max_window_size: Optional[int] = None,
                 group_id: Optional[str] = None):
        """
        Args:
            embedding_fn: Function that converts text to embeddings
            eps: Maximum distance between samples for DBSCAN (0.35-0.45 works well)
            min_samples: Minimum samples per cluster (1 for our case)
            max_window_size: Optional max tuples per window
        """
        super().__init__(max_window_size=max_window_size, group_id=group_id)
        self.embedding_fn = embedding_fn
        self.eps = eps
        self.min_samples = min_samples
        self.all_embeddings: List[np.ndarray] = []
        self.all_tuples: List[dict] = []

    def assign_windows(self, tuple_data: dict, tuple_index: int, current_time: float) -> List[Window]:
        # Clustering re-runs over the whole history, so the embedding of the
        # incoming tuple has to be recorded before the continuity check.
        self.all_embeddings.append(self.embedding_fn(tuple_data.get("text", "")))
        self.all_tuples.append(tuple_data)
        return super().assign_windows(tuple_data, tuple_index, current_time)

    def _continues(self, window: Window, tuple_data: dict) -> bool:
        if len(self.all_embeddings) < 2:
            return True

        labels = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit(
            np.vstack(self.all_embeddings)
        ).labels_
        return labels[-1] == labels[-2]

    def clone(self) -> "TumblingClusteringSemanticWindow":
        return TumblingClusteringSemanticWindow(
            embedding_fn=self.embedding_fn,
            eps=self.eps,
            min_samples=self.min_samples,
            max_window_size=self.max_window_size,
            group_id=self.group_id,
        )


class TumblingEmbeddingSemanticWindow(_SequentialSemanticWindow):
    """Tumbling semantic windowing from embedding L2 distance.

    Opens a new window when the incoming tweet is farther than ``max_distance``
    from the previous tweet or from the current window centroid. Prefer this
    over :class:`TumblingClusteringSemanticWindow` for streaming topic shifts:
    incremental DBSCAN relabels the full history and tends to over-segment.
    """

    def __init__(self,
                 embedding_fn: Callable[[str], np.ndarray],
                 max_distance: float = 0.76,
                 reference: str = "centroid",
                 max_window_size: Optional[int] = None,
                 group_id: Optional[str] = None):
        if reference not in ("previous", "centroid"):
            raise ValueError("reference must be 'previous' or 'centroid'")
        super().__init__(max_window_size=max_window_size, group_id=group_id)
        self.embedding_fn = embedding_fn
        self.max_distance = max_distance
        self.reference = reference

    def _continues(self, window: Window, tuple_data: dict) -> bool:
        curr = self.embedding_fn(tuple_data.get("text", ""))
        if self.reference == "previous":
            prev = self.embedding_fn(window.tuples[-1].get("text", ""))
            ref = prev
        else:
            embs = [
                self.embedding_fn(t.get("text", ""))
                for t in window.tuples
            ]
            ref = np.mean(embs, axis=0)
        return float(np.linalg.norm(curr - ref)) <= self.max_distance

    def clone(self) -> "TumblingEmbeddingSemanticWindow":
        return TumblingEmbeddingSemanticWindow(
            embedding_fn=self.embedding_fn,
            max_distance=self.max_distance,
            reference=self.reference,
            max_window_size=self.max_window_size,
            group_id=self.group_id,
        )


class CategorySemanticWindow(_SequentialSemanticWindow):
    """Semantic windowing based on pre-defined categories."""

    def __init__(self,
                 embedding_fn: Callable[[str], np.ndarray],
                 categories: Dict[str, str],  # category name -> description
                 similarity_threshold: float = 0.2,
                 max_window_size: Optional[int] = None):
        """
        Args:
            embedding_fn: Function to compute embeddings
            categories: Dict mapping category names to their descriptions
            similarity_threshold: Threshold for category shifts
            max_window_size: Optional maximum window size
        """
        super().__init__(max_window_size=max_window_size)
        self.embedding_fn = embedding_fn
        self.categories = categories
        self.similarity_threshold = similarity_threshold
        self.current_category: Optional[str] = None

        self.category_embeddings = {
            cat: self.embedding_fn(desc).reshape(1, -1)
            for cat, desc in categories.items()
        }

    def _similarities(self, text: str) -> Dict[str, float]:
        embedding = self.embedding_fn(text).reshape(1, -1)
        return {
            cat: cosine_similarity(embedding, cat_embedding)[0][0]
            for cat, cat_embedding in self.category_embeddings.items()
        }

    def _best_category(self, tuple_data: dict) -> str:
        similarities = self._similarities(tuple_data.get("text", ""))
        return max(similarities.items(), key=lambda item: item[1])[0]

    def _continues(self, window: Window, tuple_data: dict) -> bool:
        """A window continues until the best-matching category changes."""
        if self.current_category is None:
            # The open window's category was never resolved, so take it from the
            # tuple that opened it before comparing the incoming one.
            self.current_category = self._best_category(window.tuples[-1])

        similarities = self._similarities(tuple_data.get("text", ""))
        best_category, best_score = max(similarities.items(), key=lambda item: item[1])

        # Require a margin so near-ties do not flip the category back and forth.
        margin = 0.01
        shifted = (
            best_category != self.current_category
            and best_score > self.similarity_threshold
            and best_score > similarities[self.current_category] + margin
        )
        if shifted:
            self.current_category = best_category
        return not shifted

    def clone(self) -> "CategorySemanticWindow":
        return CategorySemanticWindow(
            embedding_fn=self.embedding_fn,
            categories=self.categories,
            similarity_threshold=self.similarity_threshold,
            max_window_size=self.max_window_size,
        )
