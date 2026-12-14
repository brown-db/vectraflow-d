"""Shared event adapters over maintained window assignment and selection.

Extracted from the verified MiDe replay; these adapters do not rank or assign.
"""

import math
import time
from types import SimpleNamespace

from vectraflow.op.window.context import JevTopKWindowFunction, StatelessWindowFunction, WindowContext

SCHEMA = {"input_id": "str", "index": "int", "text": "str"}


class WindowEvents(StatelessWindowFunction):
    enable_metrics = False
    tuple_batch_size = prompt_batch_size = 1

    def __init__(self, max_window_size=None):
        self.max_window_size = max_window_size

    async def process(self, elements, context):
        reason = "eof" if math.isinf(context.get_end_time()) else (
            "size" if self.max_window_size and len(elements) >= self.max_window_size
            else "semantic"
        )
        return [{
            "type": "window", "window_id": context.get_window_id(),
            "count": len(elements), "input_ids": [row["input_id"] for row in elements],
            "input_indexes": [row["index"] for row in elements], "reason": reason,
            "_arrivals": [row["_arrival_monotonic_s"] for row in elements],
        }]

    def get_output_schema(self):
        return {"window_id": "str", "count": "int", "input_ids": "array"}


class WindowTopKEvents(WindowEvents):
    """Adapt the maintained per-window selector into one auditable window event."""

    enable_metrics = True

    def __init__(self, *, k, question, model, url, timeout, max_window_size=None):
        super().__init__(max_window_size)
        self.selector = JevTopKWindowFunction(
            k=k, input_schema=dict(SCHEMA), scoring_instruction=question,
            model_name=model, base_url=url, text_fields=["text"],
            include_field_names=False, prompt_batch_size=1,
            request_timeout_s=timeout, enable_metrics=True,
        )
        self.processing_time_s = 0.0

    @property
    def _topk_instance(self):
        # WindowedOp's existing cleanup hook owns the selector's client too.
        return self.selector.topk_op

    async def process(self, elements, context):
        event = (await super().process(elements, context))[0]
        op = self.selector._get_topk_instance()
        before_requests = op.jev_metrics.total_requests
        before_errors = op.jev_metrics.total_errors
        # Capture this window's evaluation records, including scores, without
        # retaining a second copy of the entire stream on the parent operator.
        records = SimpleNamespace(_actual_results=[])
        local_context = WindowContext(context.metadata, parent_operator=records)
        started = time.perf_counter()
        try:
            selected = await self.selector.process(elements, local_context)
        finally:
            elapsed = time.perf_counter() - started
            self.processing_time_s += elapsed
        requests = op.jev_metrics.total_requests - before_requests
        errors = op.jev_metrics.total_errors - before_errors
        # ScoredTopKOp catches scoring exceptions and can substitute zeros. A
        # window is publishable only after every item got a successful decision.
        if errors or requests != len(elements):
            raise RuntimeError(
                f"sem_topk failed for {context.get_window_id()}: "
                f"{requests}/{len(elements)} decisions, {errors} inference errors"
            )
        scores = {row["input_id"]: row["llm_score"]
                  for row in records._actual_results if row.get("input_id") is not None}
        event["selected"] = [
            {"input_id": row["input_id"], "index": row["index"],
             "text": row["text"], "probability": scores[row["input_id"]]}
            for row in selected or [] if row.get("input_id") is not None
        ]
        if len(event["selected"]) != min(self.selector.k, len(elements)):
            raise RuntimeError("sem_topk returned an incomplete selection")
        event["topk_processing_s"] = elapsed
        event["topk_requests"] = requests
        return [event]
