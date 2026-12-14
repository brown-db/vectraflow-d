"""Window metadata and tracing over the maintained LLM aggregate implementation."""

import asyncio
import time

from vectraflow.constants import DEFAULT_ID_COL
from vectraflow.model.model import ModelType
from vectraflow.op.agg_impl.llm_agg_impl import LLMAggImplBase
from vectraflow.op.window.functions import LLMAggWindowFunction
from vectraflow.watchlist.engine import RunFailure
from .structured import validate_fields
from .window_events import WindowEvents


class TracedWindowAggregate(WindowEvents):
    def __init__(self, step, fields, client, trace, source, window_id, max_window_size):
        super().__init__(max_window_size)
        self.step, self.trace, self.source, self.window_id = step, trace, source, window_id
        self.seen = []
        # The prototype is never filled. The maintained window function clones
        # it for each completed window; every clone shares the run-owned client.
        impl = LLMAggImplBase(
            input_schema={k: fields[k] for k in step.params.input_fields},
            output_schema=dict(step.params.output_fields), model_name=ModelType.VLLM,
            agg_instruction_section=step.params.instruction,
            tuple_batch_size=1, prompt_batch_size=1, enable_metrics=False,
            model_client=client, strict_output=True)
        self.delegate = LLMAggWindowFunction(impl)

    def get_output_schema(self):
        return {"window_id": "str", "count": "int", "input_ids": "array", "value": "object"}

    async def process(self, elements, context):
        if not elements:
            return None
        event = (await super().process(elements, context))[0]
        closed = {k: v for k, v in event.items() if k != "_arrivals"}
        self.trace.emit("window_closed", closed, self.window_id)
        projected = [{**{k: row[k] for k in self.step.params.input_fields},
                      DEFAULT_ID_COL: row["input_id"]} for row in elements]
        self.trace.emit("operator_input", {"window_id": event["window_id"], "input_ids": event["input_ids"],
                        "value": [{k: row[k] for k in self.step.params.input_fields} for row in projected]}, self.step.id)
        started = time.monotonic()
        try:
            result = await self.delegate.process(projected)
            if not result or len(result) != 1:
                raise ValueError("expected one aggregate per nonempty window")
            validate_fields(result[0], self.step.params.output_fields)
            event.update(type="window_aggregate", value={k: result[0][k] for k in self.step.params.output_fields},
                         aggregation_processing_s=time.monotonic() - started)
            now = time.monotonic()
            self.trace.emit("aggregate_result", {
                **{k: v for k, v in event.items() if k != "_arrivals"}, "outcome": "generated",
                "processing_s": event["aggregation_processing_s"],
                "arrival_to_emission_s": [now - stamp for stamp in event["_arrivals"]],
                "before_source_eof": not self.source.finished}, self.step.id)
            self.seen.extend(event["input_ids"])
            return [event]
        except BaseException as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            self.trace.emit("aggregate_result", {
                "window_id": event["window_id"], "input_ids": event["input_ids"],
                "outcome": "cancelled" if cancelled else "error",
                "error_code": "cancelled" if cancelled else "aggregation_failed",
                "processing_s": time.monotonic() - started}, self.step.id)
            if cancelled:
                raise
            raise RunFailure("aggregation_failed") from None
