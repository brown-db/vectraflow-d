"""Semantic windows whose continuity decision is a JEV yes/no.

``noul`` is P(yes). The tuple stays in the open window when that probability
is at least ``threshold``; otherwise the window closes. Plain loops use the
synchronous API; WindowedOp awaits online tumbling assignment through JevClient.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence
import math

import httpx

from vectraflow.constants import DEFAULT_VLLM_JEV_MODEL, DEFAULT_VLLM_JEV_URL
from vectraflow.op.window.assigners import (
    Window,
    _SequentialSemanticWindow,
)

DEFAULT_CONTINUITY_INSTRUCTION = (
    "Are the previous input and the current input part of the same continuing "
    "event, topic, or story? Answer yes when they are the same thread, including "
    "a different aspect, a reply, or a fact-check. Answer no when the subject changes."
)


class JevContinuity:
    """One yes/no continuity question against a JEV server."""

    def __init__(
        self,
        instructions: str = DEFAULT_CONTINUITY_INSTRUCTION,
        threshold: float = 0.5,
        text_field: str = "text",
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        request_timeout_s: float = 120.0,
    ):
        self.instructions = instructions
        self.threshold = float(threshold)
        self.text_field = text_field
        self.model_name = model_name or DEFAULT_VLLM_JEV_MODEL
        self.base_url = (
            base_url or os.environ.get("VLLM_JEV_BASE_URL", DEFAULT_VLLM_JEV_URL)
        ).rstrip("/")
        self._http = httpx.Client(timeout=request_timeout_s)
        self.request_timeout_s = request_timeout_s
        self.decisions = 0
        self.errors = 0
        self.request_time_s = 0.0
        self._async_client = None
        self.scores_by_index: dict[int, float] = {}
        # Keyed by (previous index, current index). Prefetch scores consecutive
        # pairs; a comparison against a different previous tuple is a new decision.
        self._pair_scores: dict[tuple[int, int], float] = {}

    def text_of(self, tuple_data: dict) -> str:
        value = tuple_data.get(self.text_field)
        if value is not None and str(value).strip():
            return str(value).strip()
        parts = []
        for key, item in tuple_data.items():
            if key.startswith("_") or key in {"index", "timestamp", "id"}:
                continue
            if item is None:
                continue
            text = str(item).strip()
            if text:
                parts.append(text)
        return "\n".join(parts)

    def _state(self, previous: dict, current: dict) -> str:
        return (
            f"Previous:\n{self.text_of(previous)}\n\nCurrent:\n{self.text_of(current)}"
        )

    async def prefetch_consecutive(self, tuples: Sequence[dict], concurrency: int) -> None:
        """Score every consecutive pair with ``concurrency`` requests in flight.

        Later ``continues`` calls reuse these scores, matching the pairwise LLM
        window, which prefetches every pair before it assigns windows.
        """
        pairs = list(zip(tuples, tuples[1:]))
        if not pairs:
            return
        from vectraflow.model.jev import create_jev_client

        client = create_jev_client(
            self.model_name, self.base_url, self.request_timeout_s
        )
        try:
            decisions = await client.decide_batch(
                [self._state(previous, current) for previous, current in pairs],
                self.instructions,
                question_type="noul",
                max_concurrency=max(1, int(concurrency)),
            )
        finally:
            await client.close()
        for (previous, current), decision in zip(pairs, decisions):
            if decision.error:
                self.errors += 1
            probability = 0.0 if decision.error else float(decision.probability)
            key = self._pair_key(previous, current)
            if key is not None:
                self._pair_scores[key] = probability
                self.scores_by_index[key[1]] = probability

    @staticmethod
    def _pair_key(previous: dict, current: dict):
        prev = previous.get("index") if isinstance(previous, dict) else None
        cur = current.get("index") if isinstance(current, dict) else None
        if isinstance(prev, int) and isinstance(cur, int):
            return (prev, cur)
        return None

    def continues(self, previous: dict, current: dict) -> bool:
        key = self._pair_key(previous, current)
        if key is not None and key in self._pair_scores:
            self.decisions += 1
            return self._pair_scores[key] >= self.threshold
        state = self._state(previous, current)
        probability, error = self._yes_probability(state)
        self.decisions += 1
        if key is not None:
            self._pair_scores[key] = probability
            self.scores_by_index[key[1]] = probability
        if error:
            self.errors += 1
            return False
        return probability >= self.threshold

    def _yes_probability(self, state: str) -> tuple[float, Optional[str]]:
        payload = {
            "state": state,
            "questions": {"q": {"type": "noul", "instructions": self.instructions}},
        }
        try:
            response = self._http.post(f"{self.base_url}/v1/systemone", json=payload)
        except Exception as exc:
            return 0.0, repr(exc)
        if response.status_code != 200:
            return 0.0, f"HTTP {response.status_code}: {response.text[:300]}"
        answer = ((response.json() or {}).get("answers") or {}).get("q") or {}
        probability = answer.get("noul")
        if probability is None:
            return 0.0, f"missing 'noul' in answer: {answer}"
        return float(probability), None

    def close(self) -> None:
        self._http.close()

    async def aclose(self) -> None:
        self.close()
        if self._async_client is not None:
            await self._async_client.close()

    async def continues_async(self, previous: dict, current: dict) -> bool:
        """Online decision using the maintained async client, without prefetch.

        Errors abort assignment so they cannot masquerade as semantic cuts.
        The synchronous benchmark API retains its historical error behavior.
        """
        if self._async_client is None:
            from vectraflow.model.jev import create_jev_client
            self._async_client = create_jev_client(
                self.model_name, self.base_url, self.request_timeout_s
            )
        self.decisions += 1
        decision = await self._async_client.decide(
            self._state(previous, current), self.instructions, question_type="noul"
        )
        self.request_time_s += decision.latency_s
        probability = decision.probability
        if decision.error or not math.isfinite(probability) or not 0 <= probability <= 1:
            self.errors += 1
            raise RuntimeError(f"Jev continuity failed: {decision.error or 'invalid probability'}")
        # Online processing does not retain a growing pair cache.
        return probability >= self.threshold


class _JevWindowConfig:
    def __init__(
        self,
        instructions: str,
        threshold: float,
        text_field: str,
        model_name: Optional[str],
        base_url: Optional[str],
    ):
        self.continuity_instruction = instructions
        self.threshold = threshold
        self.text_field = text_field
        self.model_name = model_name
        self.base_url = base_url
        self.decider = JevContinuity(
            instructions=instructions,
            threshold=threshold,
            text_field=text_field,
            model_name=model_name,
            base_url=base_url,
        )

    def _same_window(self, window: Window, tuple_data: dict) -> bool:
        if not window.tuples:
            return True
        return self.decider.continues(window.tuples[-1], tuple_data)


class TumblingJevSemanticWindow(_JevWindowConfig, _SequentialSemanticWindow):
    """One open window. JEV yes keeps it; JEV no closes it."""

    def __init__(
        self,
        instructions: str = DEFAULT_CONTINUITY_INSTRUCTION,
        threshold: float = 0.5,
        text_field: str = "text",
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        max_window_size: Optional[int] = None,
        group_id: Optional[str] = None,
    ):
        _SequentialSemanticWindow.__init__(
            self, max_window_size=max_window_size, group_id=group_id
        )
        _JevWindowConfig.__init__(
            self, instructions, threshold, text_field, model_name, base_url
        )

    def _continues(self, window: Window, tuple_data: dict) -> bool:
        return self._same_window(window, tuple_data)

    async def assign_windows_async(self, tuple_data, tuple_index, current_time):
        """Await continuity, then reuse the sequential assigner's state transition."""
        group = self._group_key(tuple_data)
        window = self._current(group)
        should_close = False
        if window is not None and window.tuples:
            at_capacity = (
                self.max_window_size is not None
                and len(window.tuples) >= self.max_window_size
            )
            should_close = at_capacity or not await self.decider.continues_async(
                window.tuples[-1], tuple_data
            )
        return self._assign_tuple(tuple_data, current_time, group, window, should_close)

    def clone(self) -> "TumblingJevSemanticWindow":
        return TumblingJevSemanticWindow(
            instructions=self.continuity_instruction,
            threshold=self.threshold,
            text_field=self.text_field,
            model_name=self.model_name,
            base_url=self.base_url,
            max_window_size=self.max_window_size,
            group_id=self.group_id,
        )
