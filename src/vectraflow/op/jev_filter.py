"""Filter that keeps a tuple when a Jev decision probability is at least ``threshold``.

``FilterOp`` cannot drive this endpoint: it sends chat completions and parses
generated JSON, and a Jev server returns a probability from ``/v1/systemone``
with no completion tokens. ``question_type="noul"`` uses P(yes);
``"choice"`` uses P(``positive_label``). One tuple per request;
``prompt_batch_size`` is how many of those requests run at once.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from vectraflow.constants import DEFAULT_PROMPT_BATCH_SIZE, OpType
from vectraflow.model.jev import JevDecision, create_jev_client
from vectraflow.model.model import ModelType
from vectraflow.op import Op


class JevFilterMetrics:

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total_requests = 0
        self.total_errors = 0
        self.total_latency = 0.0
        self.latencies: List[float] = []
        self.total_prompt_tokens = 0

    def add(self, decisions: Sequence[JevDecision]) -> None:
        for d in decisions:
            self.total_requests += 1
            self.total_latency += d.latency_s
            self.latencies.append(d.latency_s)
            if d.error:
                self.total_errors += 1
            meta = d.metadata or {}
            for key in ("prompt_tokens", "input_tokens", "tokens"):
                if isinstance(meta.get(key), (int, float)):
                    self.total_prompt_tokens += int(meta[key])
                    break

    def get_summary(self, name: str = "jev") -> str:
        if not self.total_requests:
            return f"📊 [{name}] No requests"
        avg = self.total_latency / self.total_requests
        return (
            f"📊 [{name}] requests: {self.total_requests}, errors: {self.total_errors}, "
            f"avg request latency: {avg:.3f}s"
            + (f", prompt tokens: {self.total_prompt_tokens}" if self.total_prompt_tokens else "")
        )


class JevFilterOp(Op):

    def __init__(
        self,
        input_schema: dict,
        filter_instruction_section: str,
        model_type: ModelType = ModelType.VLLM_JEV,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        question_type: str = "noul",
        criteria: Optional[Dict[str, str]] = None,
        positive_label: Optional[str] = None,
        threshold: float = 0.5,
        prompt_batch_size: Optional[int] = None,
        text_fields: Optional[Sequence[str]] = None,
        include_field_names: bool = True,
        probability_field: Optional[str] = None,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
        ground_truth_data: Optional[Any] = None,
        request_timeout_s: float = 120.0,
    ):
        super().__init__(enable_metrics=enable_metrics, instance_name=instance_name)
        if model_type != ModelType.VLLM_JEV:
            raise ValueError("JevFilterOp requires ModelType.VLLM_JEV")
        if question_type not in ("noul", "choice"):
            raise ValueError("JevFilterOp supports question_type 'noul' or 'choice'")
        if question_type == "choice" and (not criteria or len(criteria) < 2):
            raise ValueError("choice filters need criteria={label: description, ...} with >= 2 labels")

        self.input_schema = input_schema
        self.output_schema: dict = {"bool": bool}
        if probability_field:
            self.output_schema[probability_field] = float
        self.model_type = model_type
        self.op_type = OpType.FILTER
        self.model_name = model_name
        self.base_url = base_url
        self.question_type = question_type
        self.criteria = dict(criteria) if criteria else None
        self.positive_label = positive_label or (next(iter(self.criteria)) if self.criteria else None)
        self.threshold = float(threshold)
        self.prompt_batch_size = int(prompt_batch_size) if prompt_batch_size else DEFAULT_PROMPT_BATCH_SIZE
        self.tuple_batch_size = 1
        self.text_fields: List[str] = list(text_fields) if text_fields else list(input_schema.keys())
        self.include_field_names = include_field_names
        self.probability_field = probability_field
        self.request_timeout_s = request_timeout_s
        self._ground_truth_data = ground_truth_data
        self.prompt_args = {"filter_instruction_section": filter_instruction_section}
        self.filter_instruction_section = filter_instruction_section

        self.client = create_jev_client(model_name, base_url, request_timeout_s)
        self.jev_metrics = JevFilterMetrics() if enable_metrics else None

    def get_output_schema(self) -> dict:
        return self.output_schema

    def _get_batching_size(self) -> int:
        return self.prompt_batch_size

    def _get_tuple_batch_size(self) -> int:
        return 1

    def get_generator_metrics_summary(self) -> str:
        if self.jev_metrics:
            return self.jev_metrics.get_summary(f"jev:{self.client.model}")
        return "Metrics disabled"

    async def cleanup(self):
        await self.client.close()

    def clone(self) -> "JevFilterOp":
        return JevFilterOp(
            input_schema=self.input_schema,
            filter_instruction_section=self.filter_instruction_section,
            model_type=self.model_type,
            model_name=self.model_name,
            base_url=self.base_url,
            question_type=self.question_type,
            criteria=self.criteria,
            positive_label=self.positive_label,
            threshold=self.threshold,
            prompt_batch_size=self.prompt_batch_size,
            text_fields=self.text_fields,
            include_field_names=self.include_field_names,
            probability_field=self.probability_field,
            enable_metrics=self.enable_metrics,
            instance_name=self._instance_name,
            ground_truth_data=self._ground_truth_data,
            request_timeout_s=self.request_timeout_s,
        )

    def build_state(self, tuple_data: dict) -> str:
        parts = []
        for name in self.text_fields:
            if name not in tuple_data:
                continue
            value = tuple_data[name]
            if value is None:
                continue
            text = str(value).strip()
            if not text:
                continue
            parts.append(f"{name}: {text}" if self.include_field_names else text)
        return "\n".join(parts)

    async def decide(self, tuples: List[dict]) -> List[JevDecision]:
        states = [self.build_state(t) for t in tuples]
        decisions = await self.client.decide_batch(
            states,
            self.filter_instruction_section,
            question_type=self.question_type,
            criteria=self.criteria,
            positive_label=self.positive_label,
            max_concurrency=self.prompt_batch_size,
        )
        if self.jev_metrics is not None:
            self.jev_metrics.add(decisions)
        return decisions

    def keep(self, decision: JevDecision) -> bool:
        return decision.error is None and decision.probability >= self.threshold

    async def predict(self, tuples: List[dict]) -> List[dict]:
        decisions = await self.decide(tuples)
        return [
            {"bool": self.keep(d), "prob": d.probability, "latency_s": d.latency_s, "error": d.error}
            for d in decisions
        ]

    async def process(self, tuples: List[dict]) -> Optional[List[dict]]:
        if not tuples:
            return None
        decisions = await self.decide(tuples)
        kept: List[dict] = []
        for tuple_data, decision in zip(tuples, decisions):
            if not self.keep(decision):
                continue
            result = tuple_data.copy()
            if self.probability_field:
                result[self.probability_field] = decision.probability
            kept.append(result)
        return kept
