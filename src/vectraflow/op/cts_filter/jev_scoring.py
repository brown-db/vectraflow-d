import math

from typing import Dict, List, Optional, Sequence

from vectraflow.constants import DEFAULT_PROMPT_BATCH_SIZE
from vectraflow.model.jev import create_jev_client
from vectraflow.op.jev_filter import JevFilterMetrics

class _JevPromptScorer:
    """Shared Jev client for standing-prompt filters and top-k. Not an operator."""

    def _init_jev_scorer(
        self,
        *,
        input_schema: dict,
        model_name: Optional[str],
        base_url: Optional[str],
        question_type: str,
        criteria: Optional[Dict[str, str]],
        positive_label: Optional[str],
        threshold: float,
        prompt_batch_size: Optional[int],
        text_fields: Optional[Sequence[str]],
        include_field_names: bool,
        enable_metrics: bool,
        request_timeout_s: float,
        model_client=None,
        strict_errors: bool = False,
    ) -> None:
        if question_type not in ("noul", "choice"):
            raise ValueError("Jev filters support question_type 'noul' or 'choice'")
        if question_type == "choice" and (not criteria or len(criteria) < 2):
            raise ValueError(
                "choice filters need criteria={label: description, ...} with >= 2 labels"
            )
        self.model_name = model_name
        self.base_url = base_url
        self.question_type = question_type
        self.criteria = dict(criteria) if criteria else None
        self.positive_label = positive_label or (
            next(iter(self.criteria)) if self.criteria else None
        )
        self.threshold = float(threshold)
        self.prompt_batch_size = (
            int(prompt_batch_size) if prompt_batch_size else DEFAULT_PROMPT_BATCH_SIZE
        )
        self.text_fields: List[str] = (
            list(text_fields) if text_fields else [
                name for name, field_type in input_schema.items() if field_type == "str"
            ]
        )
        self.include_field_names = include_field_names
        self.request_timeout_s = request_timeout_s
        self._injected_model_client = model_client
        self.strict_errors = strict_errors
        self.jev_client = model_client if model_client is not None else create_jev_client(model_name, base_url, request_timeout_s)
        self.jev_metrics = JevFilterMetrics() if enable_metrics else None

    def build_state(self, tuple_data: dict) -> str:
        parts = []
        for name in self.text_fields:
            if name not in tuple_data or tuple_data[name] is None:
                continue
            text = str(tuple_data[name]).strip()
            if not text:
                continue
            parts.append(f"{name}: {text}" if self.include_field_names else text)
        return "\n".join(parts)

    async def _jev_decisions(self, tuples: List[dict], prompt: str, *, max_concurrency: Optional[int] = None):
        if not tuples:
            return []
        decisions = await self.jev_client.decide_batch(
            [self.build_state(tuple_data) for tuple_data in tuples],
            prompt,
            question_type=self.question_type,
            criteria=self.criteria,
            positive_label=self.positive_label,
            max_concurrency=max_concurrency or self.prompt_batch_size,
        )
        if len(decisions) != len(tuples):
            raise ValueError(
                "Length mismatch: Jev decisions and tuples must have the same length."
                f"\ndecisions: {decisions}"
            )
        if self.strict_errors and any(
            decision.error or type(decision.probability) not in (int, float) or not math.isfinite(decision.probability) or not 0 <= decision.probability <= 1
            for decision in decisions
        ):
            raise ValueError("standing prompt decision failed")
        if self.jev_metrics is not None:
            self.jev_metrics.add(decisions)
        return decisions

    async def _jev_keep_flags(
        self,
        tuples: List[dict],
        prompt: str,
        *,
        max_concurrency: Optional[int] = None,
    ) -> List[bool]:
        decisions = await self._jev_decisions(
            tuples, prompt, max_concurrency=max_concurrency
        )
        return [
            decision.error is None and decision.probability >= self.threshold
            for decision in decisions
        ]

    async def _jev_scores(
        self,
        tuples: List[dict],
        prompt: str,
        *,
        max_concurrency: Optional[int] = None,
    ) -> List[float]:
        """P(yes) per tuple. A failed decision scores 0."""
        decisions = await self._jev_decisions(
            tuples, prompt, max_concurrency=max_concurrency
        )
        return [
            0.0 if decision.error else float(decision.probability)
            for decision in decisions
        ]

    def _jev_metrics_summary(self) -> str:
        if self.jev_metrics:
            model = getattr(self.jev_client, "model", self.model_name or "jev")
            return self.jev_metrics.get_summary(f"jev:{model}")
        return "Metrics disabled"

    async def _close_jev(self) -> None:
        client = getattr(self, "jev_client", None)
        if client is not None:
            await client.close()
