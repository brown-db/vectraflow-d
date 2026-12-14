"""Observe maintained dynamic assignment; publish stable identities and bounded catalog."""

import asyncio
import time

from vectraflow.model.model import ModelType
from vectraflow.op.llm_group_by import LLMGroupByOp
from vectraflow.op.group_by_impl.dynamic_llm_group_by import GroupCapacityError
from vectraflow.watchlist.engine import RunFailure
from .spec import GROUP_FIELDS


class TracedGroupBy(LLMGroupByOp):
    def __init__(self, step, fields, client, trace, source):
        super().__init__(input_schema={k: fields[k] for k in step.params.input_fields},
                         output_schema={}, model_type=ModelType.VLLM,
                         group_by_instruction_section=step.params.instruction,
                         variant="dynamic_llm", max_groups=step.params.max_groups,
                         tuple_batch_size=1, prompt_batch_size=1, enable_metrics=False,
                         instance_name=step.id, model_client=client, strict_output=True,
                         history_limit=step.params.history_limit)
        self.step, self.trace, self.source = step, trace, source
        self.fields = {**fields, **GROUP_FIELDS}
        self.seen, self.emitted, self.error = [], [], None
        self.catalog = {}

    def get_output_schema(self):
        return dict(self.fields)

    def _get_batching_size(self):
        return 1

    async def process(self, tuples):
        started = time.monotonic()
        ids = [row["input_id"] for row in tuples]
        self.trace.emit("operator_input", {"input_ids": ids,
                        "value": [{k: row[k] for k in self.input_schema} for row in tuples]}, self.step.id)
        try:
            if len(tuples) != 1:
                raise ValueError("group assignment requires one arrival")
            result = await super().process(tuples)
            if len(result) != 1 or any(result[0].get(k) != v for k, v in tuples[0].items()):
                raise ValueError("group assignment changed upstream state")
            row = result[0]
            name = row["group_name"]
            created = name not in self.catalog
            if created:
                self.catalog[name] = {"group_id": f"{self.step.id}:group-{len(self.catalog) + 1}",
                                      "group_name": name, "group_description": row["group_description"],
                                      "count": 0}
            group = self.catalog[name]
            group["count"] += 1
            row["group_id"] = group["group_id"]
            timing = {"processing_s": time.monotonic() - started,
                      "arrival_to_emission_s": time.monotonic() - tuples[0]["_arrival_monotonic_s"],
                      "before_source_eof": not self.source.finished}
            if created:
                self.trace.emit("group_catalog", {"input_ids": ids, "change": "created",
                                "group": dict(group), "groups": [dict(g) for g in self.catalog.values()],
                                **timing}, self.step.id)
            self.trace.emit("group_assignment", {"input_ids": ids, "outcome": "assigned",
                            "created": created, "group": dict(group),
                            "value": {k: row[k] for k in self.fields}, **timing}, self.step.id)
            self.seen.extend(ids)
            self.emitted.extend(ids)
            return result
        except BaseException as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            code = "cancelled" if cancelled else "group_capacity_exceeded" if isinstance(exc, GroupCapacityError) else "group_assignment_failed"
            self.trace.emit("group_assignment", {"input_ids": ids, "outcome": "cancelled" if cancelled else "error",
                            "error_code": code, "processing_s": time.monotonic() - started}, self.step.id)
            if cancelled:
                raise
            self.error = RunFailure(code)
            raise self.error from None
