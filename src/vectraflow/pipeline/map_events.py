"""Observe maintained semantic mapping and enforce the declared row contract."""

import asyncio
import time

from vectraflow.model.model import ModelType
from vectraflow.model.vllm import VLLMClient
from vectraflow.op.map import MapOp
from vectraflow.watchlist.engine import RunFailure
from .structured import validate_fields


class GenerativeClient(VLLMClient):
    """Existing structured completion transport with explicit identity verification."""

    async def provenance(self, profile):
        try:
            response = await self._http_client.get(f"{self.client.base_url}models")
            response.raise_for_status()
            matches = [m for m in response.json()["data"] if m["id"] == profile.model]
            if len(matches) != 1:
                raise ValueError("generative identity must be unique")
            served = matches[0]
            if profile.checkpoint and served.get("checkpoint") != profile.checkpoint:
                raise ValueError("checkpoint mismatch")
            return {"backend": "generative", "mode": "live", "model": profile.model,
                    "checkpoint": served.get("checkpoint"),
                    "checkpoint_verified": bool(profile.checkpoint), "synthetic": False}
        except Exception:
            raise RunFailure("generative_identity_failed") from None


class TracedMap(MapOp):
    def __init__(self, step, fields, client, trace, source):
        super().__init__(input_schema={k: fields[k] for k in step.params.input_fields},
                         output_schema=dict(step.params.output_fields), model_type=ModelType.VLLM,
                         map_instruction_section=step.params.instruction,
                         tuple_batch_size=1, prompt_batch_size=1, enable_metrics=False,
                         instance_name=step.id, model_client=client, strict_output=True)
        self.step, self.trace, self.source = step, trace, source
        self.fields = {**fields, **step.params.output_fields}
        self.seen, self.emitted, self.error = [], [], None

    def get_output_schema(self):
        return dict(self.fields)

    def _get_batching_size(self):
        return 1

    async def process(self, tuples):
        started = time.monotonic()
        ids = [r["input_id"] for r in tuples]
        self.trace.emit("operator_input", {"input_ids": ids,
                        "value": [{k: row[k] for k in self.input_schema} for row in tuples]}, self.step.id)
        try:
            result = await super().process(tuples)
            for original, mapped in zip(tuples, result):
                # Generator preserves inputs; enforce that invariant at this boundary.
                if any(mapped.get(k) != v for k, v in original.items()):
                    raise ValueError("upstream field changed")
                validate_fields(mapped, self.step.params.output_fields)
                self.trace.emit("map_result", {"input_ids": [original["input_id"]], "outcome": "generated",
                                "value": {k: mapped[k] for k in self.fields},
                                "processing_s": time.monotonic() - started,
                                "arrival_to_emission_s": time.monotonic() - original["_arrival_monotonic_s"],
                                "before_source_eof": not self.source.finished}, self.step.id)
            self.seen.extend(ids)
            self.emitted.extend(row["input_id"] for row in result)
            return result
        except BaseException as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            self.trace.emit("map_result", {"input_ids": ids, "outcome": "cancelled" if cancelled else "error",
                            "error_code": "cancelled" if cancelled else "map_failed",
                            "processing_s": time.monotonic() - started}, self.step.id)
            if cancelled:
                raise
            self.error = RunFailure("map_failed")
            raise self.error from None
