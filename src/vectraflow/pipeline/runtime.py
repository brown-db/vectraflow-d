"""Materialize the validated subset into the maintained queued ExecutionGraph.

Adapters publish observations. Operators own all assignment, scoring and ranking.
"""

import asyncio
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import csv
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

from .spec import PipelineSpec, executable_plan
from .history import History, bound_observations, bound_metrics, prune_articles
from .window_events import WindowEvents, WindowTopKEvents
from .map_events import GenerativeClient, TracedMap
from .group_events import TracedGroupBy
from .aggregate_events import TracedWindowAggregate
from .spec import ARTICLE_FIELDS
from vectraflow.core.execution_graph import ExecutionGraph
from vectraflow.op import Op
from vectraflow.op.source import SourceOp
from vectraflow.op.cts_topk import CtsJevTopKOp
from vectraflow.op.cts_filter.jev import CtsJevFilterOp
from vectraflow.op.window.jev import TumblingJevSemanticWindow
from vectraflow.op.window.windowed_op import WindowedOp
from vectraflow.watchlist.engine import DATA, Run, RunFailure, Settings, reduce_event
from vectraflow.watchlist.live import PublishTopK, ObservedClient, prepare_client, model_provenance
from vectraflow.watchlist.schema import RunRequest

ROW_SCHEMA = ARTICLE_FIELDS
MIDE = Path(__file__).resolve().parents[3] / "examples/data/mide.tsv"


def load_source(source):
    if source.type != "replay":
        return []  # external sources open only when execution starts
    if source.count == 0:
        return []
    if source.dataset == "w2e_cuba":
        path = Path(os.environ.get("VECTRAFLOW_W2E_CAPTURE", str(DATA)))
        if not path.is_file():
            raise ValueError("W2E text is not distributed. Set VECTRAFLOW_W2E_CAPTURE to your local article JSON; see docs/datasets.md.")
        original = json.loads(path.read_text())["articles"]
        original = sorted(original, key=lambda r: r["published_at"])
        rows = [{**r, "input_id": r["id"], "index": i} for i, r in
                enumerate(original[source.offset:source.offset + source.count], source.offset)]
    else:
        path = Path(os.environ.get("VECTRAFLOW_MIDE_TSV", str(MIDE)))
        if not path.is_file():
            raise ValueError("MiDe22 post text is not distributed. Set VECTRAFLOW_MIDE_TSV to your local hydrated TSV; see docs/datasets.md.")
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            rows = [{"id": f"{i}:{r['tweet_id']}", "input_id": f"{i}:{r['tweet_id']}",
                     "index": i, "text": r["text"], "published_at": ""}
                    for i, r in enumerate(islice(reader, source.offset, source.offset + source.count), source.offset)]
    if len(rows) != source.count or any(not r["text"].strip() for r in rows):
        raise ValueError("source slice must contain exactly count nonempty articles")
    return rows


class Trace:
    def __init__(self, plan, callback=None):
        self.plan = deepcopy(plan)
        self.id = str(uuid4())
        self.started = time.monotonic()
        self.history = History(plan)
        self.events = self.history.events
        self.errors_by_step = {}
        self.callback = callback
        self.errors = 0

    def emit(self, kind, data, step_id=None, native_event=None, *, lineage=None, timing=None):
        event = {"schema_version": "pipeline.events.v1", "run_id": self.id,
                 "seq": self.history.seq + 1, "type": kind, "step_id": step_id,
                 "elapsed_s": time.monotonic() - self.started,
                 "emitted_at": datetime.now(timezone.utc).isoformat(), "data": deepcopy(data)}
        # Optional common fields; unfamiliar typed payloads remain valid and intact.
        article = data.get("article")
        inferred_ids = data.get("input_ids") or ([data["article_id"]] if "article_id" in data else
                       [data["trigger_article_id"]] if "trigger_article_id" in data else
                       [article["id"]] if isinstance(article, dict) and "id" in article else [])
        event["lineage"] = deepcopy(lineage if lineage is not None else {"input_ids": inferred_ids})
        for key in ("reference_relation_id", "reference_ids"):
            if key in data:
                event["lineage"][key] = deepcopy(data[key])
        event["timing"] = deepcopy(timing if timing is not None else {
            k: data[k] for k in ("processing_s", "request_s", "arrival_to_emission_s", "topk_processing_s") if k in data})
        if native_event is not None:
            event["native_event"] = deepcopy(native_event)
        json.dumps(event, allow_nan=False)
        self.errors += int(kind in {"decision", "map_result", "aggregate_result", "group_assignment", "template_result", "join_result"} and data.get("outcome") == "error")
        if kind in {"decision", "map_result", "aggregate_result", "group_assignment", "template_result", "join_result"} and data.get("outcome") == "error":
            self.errors_by_step[step_id] = self.errors_by_step.get(step_id, 0) + 1
        self.history.accept(event)
        if self.callback:
            self.callback(deepcopy(event))
        return event


class WatchRun(Run):
    """Reuse watchlist.v1 reducer/publication without changing its event schema."""

    def __init__(self, request, total, trace, source_id, step_id):
        self.trace, self.source_id, self.step_id = trace, source_id, step_id
        self.ready = False
        super().__init__(request, total)
        self.ready = True

    def publish(self, kind, data):
        if kind == "ranking_update":
            selected = {item["article_id"] for item in data["items"]}
            articles = [{**{k: row[k] for k in ROW_SCHEMA},
                         **({"provenance": deepcopy(row["provenance"])} if "provenance" in row else {})}
                        for row in self.ranked_records() if row["id"] in selected]
            data = {**data, "ranked_articles": articles}
            # Source queues may be ahead of scoring. Rehydrate from the actual
            # heap, whose working rows never expire with inspection history.
            self.state["articles"].update((row["id"], row) for row in articles)
        event = {"schema_version": self.state["schema_version"], "run_id": self.id,
                 "mode": self.request.mode, "seq": self.state["seq"] + 1,
                 "type": kind, "emitted_at": datetime.now(timezone.utc).isoformat(),
                 "elapsed_s": time.monotonic() - self.started, "data": deepcopy(data)}
        self.events.append(event)
        del self.events[:-self.trace.history.limit]
        reduce_event(self.state, event)
        prune_articles(self.state["articles"], {self.step_id: self.state["watchlists"]}, self.trace.history.limit)
        if kind == "run_created":
            self.initial_event = deepcopy(event)
        if not self.ready:
            return event
        name = kind if kind in {"article", "decision", "ranking_update"} else f"watchlist_{kind}"
        self.trace.emit(name, data, self.source_id if kind == "article" else self.step_id, event)
        return event


class TraceSource(SourceOp):
    """Bridge any RecordSource into the maintained graph's bounded queue."""
    def __init__(self, spec, rows, trace, watch):
        super().__init__(data=[], schema=dict(ROW_SCHEMA), stamp_arrival=True)
        from .sources import record_source
        self.spec, self.trace, self.watch = spec, trace, watch
        self.records = record_source(spec, rows, self.status)
        self.seen = []
        self.input_digest = hashlib.sha256()

    async def cleanup(self):
        await self.records.aclose()

    def status(self, state, data=None):
        statistics = getattr(self.records, "statistics", None)
        self.trace.emit("source_status", {"state": state, "source_type": self.spec.type,
                        "emitted_count": self.emitted_count, **(data or {}),
                        **({"statistics": dict(statistics)} if statistics is not None else {})}, self.spec.id)

    async def _emit_record(self, row):
        if "provenance" in row:
            row["provenance"] = {**row["provenance"], "source_id": self.spec.id}
        row.setdefault("__id__", row["input_id"])
        row["_arrival_monotonic_s"] = time.monotonic()
        # Publish the arrival before downstream decisions can observe the record.
        data = {"article": {k: row[k] for k in ROW_SCHEMA},
                "arrival_elapsed_s": row["_arrival_monotonic_s"] - self.trace.started}
        if "provenance" in row:
            data["article"]["provenance"] = row["provenance"]
        if self.watch:
            self.watch.publish("article", data)
        else:
            self.trace.emit("article", data, self.spec.id)
        public = {k: v for k, v in row.items() if not k.startswith("_")}
        normalized = (json.dumps(public, sort_keys=True) + "\n").encode()
        await self.output_queue.put(row)
        self.emitted_count += 1
        self.seen.append(row["input_id"])
        self.input_digest.update(normalized)

    async def run(self):
        self.status({"rss": "polling", "jetstream": "connecting", "replay": "replaying"}[self.spec.type])
        iterator = self.records.__aiter__()
        cancelled = False
        try:
            duration = self.spec.max_duration_s if self.spec.type != "replay" else None
            try:
                deadline = time.monotonic() + duration if duration is not None else None
                while True:
                    remaining = max(0.0, deadline - time.monotonic()) if deadline is not None else None
                    try:
                        async with asyncio.timeout(remaining):
                            row = await anext(iterator)
                    except StopAsyncIteration:
                        break
                    # A deadline stops further reads, never drops a yielded row.
                    await self._emit_record(row)
            except TimeoutError:
                self.status("development_limit_reached")
        except asyncio.CancelledError:
            cancelled = True
            self.status("cancelled")
            raise
        except Exception as exc:
            from .sources import SourceError
            code = exc.code if isinstance(exc, SourceError) else "source_failed"
            self.error = RunFailure(code)
            self.status("failed", {"code": code, "outcome": "error"})
        finally:
            await iterator.aclose()
            await self.records.aclose()
            self.finished = True
            if not cancelled:
                self.status("eof", {"input_sha256": self.input_digest.hexdigest(), "hash_format": "normalized public records as sorted JSON lines"})
                await self.output_queue.put(None)


class TraceClient:
    """Observe real JevDecision objects, with step and input lineage."""

    def __init__(self, client, trace, step_id, context, *, metadata=None, owns_client=True):
        self.client, self.trace, self.step_id, self.context = client, trace, step_id, context
        self.metadata, self.owns_client = metadata or {}, owns_client

    async def _call(self, method, *args, **kwargs):
        started = time.monotonic()
        ids, arrivals = self.context()
        try:
            result = await getattr(self.client, method)(*args, **kwargs)
            if method == "decide_batch" and len(result) != len(args[0]):
                raise ValueError("decision cardinality mismatch")
        except BaseException as exc:
            outcome = "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
            now = time.monotonic()
            self.trace.emit("decision", {**self.metadata, "input_ids": ids, "outcome": outcome,
                            "score": None, "error_code": "inference_failed" if outcome == "error" else None,
                            "processing_s": now - started,
                            "arrival_to_emission_s": [now - stamp for stamp in arrivals]}, self.step_id)
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise RunFailure("inference_failed") from None
        decisions = result if isinstance(result, list) else [result]
        now = time.monotonic()
        for i, decision in enumerate(decisions):
            invalid = bool(decision.error) or type(decision.probability) not in (int, float) or not math.isfinite(decision.probability) or not 0 <= decision.probability <= 1
            item_ids = [ids[i]] if method == "decide_batch" and len(ids) == len(decisions) else ids
            stamps = [arrivals[i]] if method == "decide_batch" and len(arrivals) == len(decisions) else arrivals
            self.trace.emit("decision", {
                **self.metadata, "input_ids": item_ids, "outcome": "error" if invalid else "scored",
                "score": None if invalid else decision.probability,
                "error_code": "inference_failed" if invalid else None,
                "request_s": decision.latency_s, "processing_s": now - started,
                "arrival_to_emission_s": [now - stamp for stamp in stamps],
                "timing_scope": "observed decision dispatch through result; input arrivals measured separately",
            }, self.step_id)
        return result

    async def decide(self, *args, **kwargs):
        return await self._call("decide", *args, **kwargs)

    async def decide_batch(self, *args, **kwargs):
        return await self._call("decide_batch", *args, **kwargs)

    async def close(self):
        if self.owns_client:
            await self.client.close()


class TraceDecider:
    def __init__(self, delegate):
        self.delegate = delegate
        self.rows = []

    def context(self):
        return ([r["input_id"] for r in self.rows], [r["_arrival_monotonic_s"] for r in self.rows])

    async def continues_async(self, previous, current):
        self.rows = [previous, current]
        return await self.delegate.continues_async(previous, current)

    async def aclose(self):
        await self.delegate.aclose()


class TracedWindowTopK(WindowTopKEvents):
    def __init__(self, *args, trace, window_id, step_id, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace, self.window_id, self.step_id = trace, window_id, step_id
        self.rows = []
        self.seen = []

    def context(self):
        return ([r["input_id"] for r in self.rows], [r["_arrival_monotonic_s"] for r in self.rows])

    async def process(self, elements, context):
        self.rows = elements
        closed = (await WindowEvents.process(self, elements, context))[0]
        closed.pop("_arrivals")
        self.trace.emit("window_closed", closed, self.window_id)
        result = await super().process(elements, context)
        self.seen.extend(r["input_id"] for r in elements)
        return result


class TraceSink(Op):
    def __init__(self, trace, output_id, result_step, *, adapter=None, kind="rows"):
        super().__init__(enable_metrics=False, instance_name=output_id)
        self.trace, self.output_id, self.result_step = trace, output_id, result_step
        self.adapter, self.kind, self.error = adapter, kind, None

    def get_output_schema(self):
        return {}

    def _get_batching_size(self):
        return 1

    async def process(self, tuples):
        try:
            for item in tuples:
                data = self.adapter(item) if self.adapter else deepcopy(item)
                timing = ({"arrival_to_emission_s": time.monotonic() - item["_arrival_monotonic_s"]}
                          if "_arrival_monotonic_s" in item else
                          {"arrival_to_emission_s": data["arrival_to_emission_s"]} if "arrival_to_emission_s" in data else {})
                self.trace.emit("output", {"producer_step_id": self.result_step,
                                          "kind": self.kind, "value": data}, self.output_id,
                                lineage={"input_ids": data.get("input_ids", []), "producer_step_id": self.result_step,
                                         **{k: data[k] for k in ("reference_relation_id", "reference_ids", "left_input_ids", "right_input_ids") if k in data}},
                                timing=timing)
            return tuples
        except Exception as exc:
            self.error = exc
            raise


class TracedFilter(CtsJevFilterOp):
    """Observe maintained membership, never recompute threshold decisions.

    The native filter catches scoring exceptions and returns no matches. Retain
    those observable inference errors and fail the run instead of calling them
    semantic rejections. One-record batches prevent ambiguous partial membership.
    """

    def attach_trace(self, trace, step_id, source):
        self.trace, self.step_id, self.source = trace, step_id, source
        self.rows, self.seen, self.emitted, self.error = [], [], [], None

    def context(self):
        return ([r["input_id"] for r in self.rows], [r["_arrival_monotonic_s"] for r in self.rows])

    async def process(self, tuples):
        self.rows = tuples
        started, previous_errors = time.monotonic(), self.trace.errors_by_step.get(self.step_id, 0)
        for row in tuples:
            self.trace.emit("operator_input", {"input_ids": [row["input_id"]],
                            "value": {k: row[k] for k in ROW_SCHEMA}}, self.step_id)
        try:
            result = await super().process(tuples)
            failed = self.trace.errors_by_step.get(self.step_id, 0) > previous_errors
            emitted = {r["input_id"] for r in result or []}
            now = time.monotonic()
            for row in tuples:
                self.trace.emit("filter_result", {
                    "input_ids": [row["input_id"]],
                    "outcome": "error" if failed else "accepted" if row["input_id"] in emitted else "rejected",
                    "emitted": None if failed else row["input_id"] in emitted,
                    "threshold": self.threshold,
                    "processing_s": now - started,
                    "arrival_to_emission_s": now - row["_arrival_monotonic_s"],
                    "before_source_eof": not self.source.finished,
                }, self.step_id)
            if failed:
                raise RunFailure("inference_failed")
            self.seen.extend(r["input_id"] for r in tuples)
            self.emitted.extend(r["input_id"] for r in result or [])
            return result
        except Exception as exc:
            self.error = exc
            raise


class MaterializedPipeline:
    def __init__(self, plan, settings, callback):
        self._plan = deepcopy(plan)
        self.spec = PipelineSpec.model_validate(plan["spec"])
        self.settings = settings
        self.trace = Trace(plan, callback)
        self.graph = ExecutionGraph(idle_timeout_s=None, retain_results=False) if self.spec.source.type != "replay" else ExecutionGraph()
        self.nodes, self.bindings, self.clients = {}, {}, {}
        self.accounting_checks = []
        self.preparations = []
        self.watch = None
        self.output_adapter, self.output_kind, self.accounting = None, "rows", None
        self.used = False

    @property
    def plan(self):
        return deepcopy(self._plan)

    async def close(self):
        # Includes clients created before a failed partial materialization.
        tasks = [op._task for op in self.nodes.values() if getattr(op, "_task", None)]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        failed = False
        for op in self.nodes.values():
            try:
                await op.cleanup()
            except Exception:
                failed = True
        for client in self.clients.values():
            try:
                await client.close()
            except Exception:
                failed = True
        if failed:
            raise RunFailure("cleanup_failed")

    async def verify_models(self):
        """Shared metadata handshake; no source reads or inference requests."""
        provenance = {}
        for name, client in self.clients.items():
            model = self.spec.models[name]
            if model.backend in {"generative", "embedding"}:
                provenance[name] = await client.provenance(model)
            else:
                cfg = replace(self.settings, jev_model=model.model, expected_checkpoint=model.checkpoint)
                provenance[name] = await model_provenance(client, cfg, "fake" if model.backend == "fake" else "live")
        return provenance

    async def execute(self):
        if self.used:
            raise ValueError("materialized graphs are single-use; materialize a fresh run")
        self.used = True
        self.trace.emit("run_created", {"plan": self.plan})
        try:
            if self.watch:
                initial = self.watch.initial_event
                self.trace.emit("watchlist_run_created", initial["data"], self.watch.step_id, initial)
            provenance = await self.verify_models()
            source = self.nodes[self.spec.source.id]
            self.trace.emit("run_started", {"models": provenance,
                            "input_sha256": (hashlib.sha256(json.dumps(self.rows, sort_keys=True).encode()).hexdigest()
                                             if self.spec.source.type == "replay" else None),
                            "input_provenance": "preloaded replay" if self.spec.source.type == "replay" else "external arrivals; normalized input digest published at source EOF",
                            "spec_sha256": self.plan["spec_sha256"],
                            "operator_source_sha256": implementation_hashes(),
                            "runtime_revision": self.settings.provider_revision,
                            "synthetic_decisions": any(m.backend == "fake" for m in self.spec.models.values())})
            if self.watch:
                self.watch.publish("run_started", {"provenance": provenance[next(s.model for s in self.spec.steps if s.id == self.watch.step_id)]})
            async with asyncio.timeout(None if self.spec.source.type != "replay" else self.settings.max_run_s):
                for prepare in self.preparations:
                    await prepare()
                with redirect_stdout(sys.stderr):
                    await self.graph.execute()
            for op in self.nodes.values():
                if getattr(op, "error", None):
                    node_id = next(name for name, node in self.nodes.items() if node is op)
                    self.trace.emit("operator_error", {"code": "operator_failed",
                                    "step_ids": [s["id"] for s in self.plan["steps"] if s["binding"]["node_id"] == node_id]}, node_id)
                    raise RunFailure("operator_failed")
            if self.trace.errors:
                raise RunFailure("inference_failed")
            expected = source.seen if self.spec.source.type != "replay" else [r["input_id"] for r in self.rows]
            actual = self.accounting()
            source_specs = [self.spec.source] + ([self.spec.right_source] if self.spec.right_source else [])
            if actual != expected or any(self.nodes[s.id].emitted_count != s.count for s in source_specs if s.type == "replay"):
                raise RunFailure("input_accounting_failed")
            if any(not check() for check in self.accounting_checks):
                raise RunFailure("step_accounting_failed")
            if self.watch:
                self.watch.publish("completed", {"counts": deepcopy(self.watch.state["counts"])})
            self.trace.emit("completed", {"inputs": len(expected), "runtime_bindings": self.runtime_bindings()})
        except asyncio.CancelledError:
            self._failed("failed" if self.trace.errors else "cancelled", "cancelled_after_inference_error" if self.trace.errors else "cancelled")
            raise
        except Exception as exc:
            self._failed("failed", str(exc) if isinstance(exc, RunFailure) else "execution_failed")
        finally:
            try:
                await self.close()
            except Exception:
                self._failed("failed", "cleanup_failed")
        return {"status": self.trace.events[-1]["type"], "events": deepcopy(self.trace.events),
                "history": self.trace.history.metadata(), "snapshot": self.trace.history.snapshot(self.trace.id),
                "watchlist": self.watch.snapshot() if self.watch else None}

    def _failed(self, status, code):
        if self.watch:
            self.watch.publish(status, {"code": code, "counts": deepcopy(self.watch.state["counts"])})
        self.trace.emit(status, {"code": code, "inference_errors": self.trace.errors,
                                "runtime_bindings": self.runtime_bindings()})

    def runtime_bindings(self):
        return [{"node_id": name, "graph_operator_id": self.graph.op_ids.get(op),
                 "implementation": type(op).__name__} for name, op in self.nodes.items()]


def implementation_hashes():
    root = Path(__file__).parents[1]
    paths = ("core/execution_graph.py", "op/source.py", "op/cts_filter/jev.py", "op/cts_filter/prompts.py", "op/cts_filter/jev_scoring.py", "op/cts_topk/jev.py", "op/cts_topk/heaps.py",
             "op/window/jev.py", "op/window/windowed_op.py", "op/window/context.py",
             "op/jev_topk.py", "watchlist/live.py", "pipeline/runtime.py", "pipeline/spec.py",
             "pipeline/sources.py", "pipeline/jetstream.py", "pipeline/window_events.py", "pipeline/catalog.py", "pipeline/map_events.py",
             "op/map.py", "generator/generator.py", "model/vllm.py", "pipeline/aggregate_events.py",
             "pipeline/join_events.py", "op/join.py", "op/join_impl/join_impl.py", "op/embeddings_op/embedding_join.py",
             "op/embeddings_op/base.py", "model/embeddings.py", "pipeline/retrieval.py", "pipeline/group_events.py", "op/llm_group_by.py", "op/group_by_impl/dynamic_llm_group_by.py",
             "op/group_by_impl/group_by_impl.py", "pipeline/structured.py", "op/agg_impl/llm_agg_impl.py", "op/window/functions.py", "core/table.py")
    return {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}


async def build_watchlist(run, spec, settings, source, *, step=None, fields=None):
    first = step or spec.steps[0]
    params = first.params
    run.watch = WatchRun(RunRequest(mode="fake" if spec.models[first.model].backend == "fake" else "live",
                         questions=params.questions, k=params.k, eligibility_threshold=params.eligibility_threshold,
                         replay_speed=spec.source.arrival_rate if spec.source.type == "replay" else 1.0), len(run.rows), run.trace, spec.source.id, first.id)
    source.watch = run.watch
    model = spec.models[first.model]
    selector = CtsJevTopKOp(k=first.params.k, input_schema=dict(fields or ROW_SCHEMA),
        values=[q.id for q in first.params.questions], scoring_instruction_template=[q.question for q in first.params.questions],
        text_fields=["text"], include_field_names=False, prompt_batch_size=1,
        model_name=model.model, base_url=settings.jev_url or "http://development.invalid",
        request_timeout_s=settings.request_timeout_s)
    await selector.jev_client.close()
    middle = PublishTopK(run.watch, source, selector)
    run.watch.ranked_records = lambda: (row for entries in selector.ranked_groups().values() for _, _, row in entries)
    selector.jev_client = ObservedClient(run.clients[first.model], middle.observe)
    run.bindings[first.id] = selector
    run.accounting = lambda: middle.seen
    run.output_kind = "progress"
    run.output_adapter = None
    return middle


class RetainedSemanticWindow(TumblingJevSemanticWindow):
    """Observe maintained assignment with bounded retired-window bookkeeping.

    Completed windows are consumed once by WindowedOp. Never touch current
    windows or the pending emission queue when trimming the inspection copies.
    """
    def _drain(self):
        ready = super()._drain()
        if self.group_id:
            histories = self.completed_windows
            for key in list(histories):
                del histories[key][:-self.inspection_history_limit]
                if not histories[key]:
                    del histories[key]
            retained = [w for values in histories.values() for w in values]
        else:
            del self.completed_windows[:-self.inspection_history_limit]
            retained = self.completed_windows
        # Online tumbling assignment removes a closed window from active state;
        # it cannot be offered to _close again after its sole emission.
        self._closed_ids.intersection_update(w.window_id for w in [*retained, *ready])
        return ready


async def build_windows(run, spec, settings, source, *, steps=None, fields=None):
    first, last = steps or spec.steps
    model = spec.models[first.model]
    assigner = RetainedSemanticWindow(instructions=first.params.instruction, threshold=first.params.threshold,
        max_window_size=first.params.max_window_size, text_field="text", model_name=model.model,
        base_url=settings.jev_url or "http://development.invalid")
    assigner.inspection_history_limit = spec.history.server_events
    decider = TraceDecider(assigner.decider)
    assigner.decider._async_client = TraceClient(run.clients[first.model], run.trace, first.id, decider.context)
    assigner.decider = decider
    if last.op == "sem_agg":
        function = TracedWindowAggregate(last, fields or ROW_SCHEMA, run.clients[last.model], run.trace,
                                         source, first.id, first.params.max_window_size)
    else:
        model = spec.models[last.model]
        function = TracedWindowTopK(k=last.params.k, question=last.params.question, model=model.model,
            url=settings.jev_url or "http://development.invalid", timeout=settings.request_timeout_s,
            max_window_size=first.params.max_window_size, trace=run.trace, window_id=first.id, step_id=last.id)
        topk = function.selector._get_topk_instance()
        bound_metrics(topk, spec.history.server_events)
        await topk.jev_client.close()
        topk.jev_client = TraceClient(run.clients[last.model], run.trace, last.id, function.context)
    middle = WindowedOp(assigner, function)
    run.bindings.update({first.id: assigner, last.id: function})
    run.accounting = lambda: function.seen
    run.output_kind = "window_aggregate" if last.op == "sem_agg" else "window"

    def publish_window(item):
        data = dict(item)
        arrivals = data.pop("_arrivals")
        now = time.monotonic()
        data.update(arrival_to_emission_s=[now - a for a in arrivals],
                    before_source_eof=not source.finished, source_emitted_count=source.emitted_count)
        if last.op == "sem_topk":
            run.trace.emit("window", data, last.id)
        return data

    run.output_adapter = publish_window
    return middle


async def build_filter(run, spec, settings, source, step=None, fields=None):
    step = step or spec.steps[0]
    model = spec.models[step.model]
    operator = TracedFilter(input_schema=dict(fields or ROW_SCHEMA), values=[step.id],
        filter_instruction_template=[step.params.question], threshold=step.params.threshold,
        text_fields=["text"], include_field_names=False, question_type="noul", prompt_batch_size=1,
        model_name=model.model, base_url=settings.jev_url or "http://development.invalid",
        request_timeout_s=settings.request_timeout_s, enable_metrics=False, instance_name=step.id)
    await operator.jev_client.close()
    operator.attach_trace(run.trace, step.id, source)
    operator.jev_client = TraceClient(run.clients[step.model], run.trace, step.id, operator.context)
    run.bindings[step.id] = operator
    run.accounting = lambda: operator.seen
    run.output_kind = "article"
    # Do not expose monotonic clock stamps or other transport-private row fields.
    run.output_adapter = lambda row: {**{k: row[k] for k in ROW_SCHEMA}, "input_ids": [row["input_id"]], **({"provenance": row["provenance"]} if "provenance" in row else {})}
    return operator


async def build_records(run, spec, settings, source, *, steps=None, fields=None):
    fields = dict(fields or ROW_SCHEMA)
    operators = []
    for step in steps or spec.steps:
        if step.op == "sem_filter":
            op = await build_filter(run, spec, settings, source, step, fields)
        else:
            adapter = TracedGroupBy if step.op == "sem_group_by" else TracedMap
            op = adapter(step, fields, run.clients[step.model], run.trace, source)
            fields = op.get_output_schema()
            run.bindings[step.id] = op
        run.nodes[step.id] = op
        operators.append(op)
    run.accounting = lambda: operators[0].seen
    # Each downstream step must consume exactly the upstream emitted prefix.
    for previous, current in zip(operators, operators[1:]):
        run.accounting_checks.append(lambda a=previous, b=current: a.emitted == b.seen)
    run.output_kind = "record" if any(s.op in {"sem_map", "sem_group_by"} for s in spec.steps) else "article"
    run.output_adapter = lambda row: {**{k: row[k] for k in fields}, "input_ids": [row["input_id"]], **({"provenance": row["provenance"]} if "provenance" in row else {})}
    return operators


async def build_retrieval(run, spec, settings, source):
    from .retrieval import ReferenceStore, TracedReferenceRoute, TracedReferenceTopK, reference_ids
    route = spec.steps[0]
    store = ReferenceStore(spec.references, route, run.clients, run.trace)
    router = TracedReferenceRoute(store, route, run.clients[route.model], run.trace, source, settings, ROW_SCHEMA)
    run.nodes[route.id] = run.bindings[route.id] = router
    run.preparations.append(router.prepare)
    run.accounting = lambda: router.seen
    if len(spec.steps) == 1:
        run.output_kind = "reference_routes"
        run.output_adapter = lambda row: {**{k: row[k] for k in ROW_SCHEMA},
                                          "reference_matches": row["reference_matches"],
                                          "reference_relation_id": store.relation.id,
                                          "reference_ids": reference_ids(row["reference_matches"]),
                                          "input_ids": [row["input_id"]], **({"provenance": row["provenance"]} if "provenance" in row else {})}
        return [router]
    first, last = spec.steps[-2:]
    model = spec.models[first.model]
    assigner = RetainedSemanticWindow(instructions=first.params.instruction, threshold=first.params.threshold,
        max_window_size=first.params.max_window_size, text_field="text", model_name=model.model,
        base_url=settings.jev_url or "http://development.invalid")
    assigner.inspection_history_limit = spec.history.server_events
    decider = TraceDecider(assigner.decider)
    assigner.decider._async_client = TraceClient(run.clients[first.model], run.trace, first.id, decider.context)
    assigner.decider = decider
    function = TracedReferenceTopK(store, last, run.clients[last.model], run.trace, source,
                                   settings, first.id, first.params.max_window_size, ROW_SCHEMA)
    middle = WindowedOp(assigner, function)
    middle.set_instance_name(first.id)
    run.nodes[first.id] = middle
    run.bindings.update({first.id: assigner, last.id: function})
    run.accounting_checks.append(lambda: router.emitted == function.seen)
    run.output_kind = "reference_rankings"
    run.output_adapter = lambda item: dict(item)
    return [router, middle]


async def build_join(run, spec, settings, rows, right_rows):
    from .join_events import JoinReplaySource, TracedBatchJoin, public_pair
    left = JoinReplaySource(spec.source, rows, "left", run.trace)
    right = JoinReplaySource(spec.right_source, right_rows, "right", run.trace)
    step = spec.steps[0]
    join = TracedBatchJoin(step, run.clients[step.model], run.trace)
    sink = TraceSink(run.trace, spec.output.id, step.id, adapter=public_pair, kind="joined_pair")
    run.nodes.update({spec.source.id: left, spec.right_source.id: right, step.id: join, spec.output.id: sink})
    run.bindings[step.id] = join
    run.rows = [*left.public_rows, *right.public_rows]
    run.accounting = lambda: [*join.join_impl.seen_left, *join.join_impl.seen_right]
    run.graph.add_node(left)
    run.graph.add_node(right)
    run.graph.add_join_node(left, right, join)
    run.graph.add_edge(join, sink)



async def materialize(spec, *, settings=None, on_event=None):
    """Validate before allocating clients; build actual nodes without executing."""
    plan = executable_plan(spec)
    spec = PipelineSpec.model_validate(plan["spec"])
    settings = settings or Settings.from_env()
    if any(m.backend == "jev" for m in spec.models.values()) and not settings.jev_url:
        raise ValueError("Jev endpoint must be configured server-side (WATCHLIST_JEV_URL)")
    if any(m.backend == "generative" for m in spec.models.values()) and not settings.generative_url:
        raise ValueError("Generative endpoint must be configured server-side (STUDIO_GENERATIVE_URL)")
    if any(m.backend == "embedding" for m in spec.models.values()) and not settings.embedding_url:
        raise ValueError("Embedding endpoint must be configured server-side (STUDIO_EMBEDDING_URL)")
    rows = load_source(spec.source)
    right_rows = load_source(spec.right_source) if spec.right_source else None
    run = MaterializedPipeline(plan, settings, on_event)
    run.rows = rows
    try:
        for name, model in spec.models.items():
            if model.backend == "embedding":
                from .join_events import JoinEmbeddingClient
                run.clients[name] = (await settings.embedding_client_factory(model) if settings.embedding_client_factory else
                                     JoinEmbeddingClient(model.model, settings.embedding_url, settings.request_timeout_s))
            elif model.backend == "generative":
                run.clients[name] = (await settings.generative_client_factory(model) if settings.generative_client_factory else
                                     GenerativeClient(model.model, settings.generative_url, request_timeout_s=settings.request_timeout_s))
            else:
                cfg = replace(settings, jev_model=model.model, expected_checkpoint=model.checkpoint)
                run.clients[name] = await prepare_client(cfg, "fake" if model.backend == "fake" else "live")
        first = spec.steps[0]
        if first.op == "sem_join":
            await build_join(run, spec, settings, rows, right_rows)
            return run
        source = TraceSource(spec.source, rows, run.trace, None)
        run.nodes[spec.source.id] = source
        if first.op == "cts_filter":
            middles = await build_retrieval(run, spec, settings, source)
        else:
            middles, fields = [], dict(ROW_SCHEMA)
            first_seen = None
            previous_emitted = None
            for group in plan["runtime_nodes"][1:-1]:
                steps = [next(s for s in spec.steps if s.id == sid) for sid in group["step_ids"]]
                step = steps[0]
                if len(steps) == 2:
                    middle = await build_windows(run, spec, settings, source, steps=steps, fields=fields)
                    observer = run.bindings[steps[-1].id]
                elif step.op == "sem_topk" and step.params.scope == "landmark":
                    middle = await build_watchlist(run, spec, settings, source, step=step, fields=fields)
                    observer = middle
                else:
                    middle = (await build_records(run, spec, settings, source, steps=steps, fields=fields))[0]
                    fields = middle.get_output_schema()
                    observer = middle
                if first_seen is None:
                    first_seen = observer
                if previous_emitted is not None:
                    run.accounting_checks.append(lambda a=previous_emitted, b=observer: a.emitted == b.seen)
                previous_emitted = observer if hasattr(observer, "emitted") else None
                middle.set_instance_name(step.id)
                run.nodes[step.id] = middle
                middles.append(middle)
            run.accounting = lambda: first_seen.seen
        sink = TraceSink(run.trace, spec.output.id, spec.steps[-1].id,
                         adapter=run.output_adapter, kind=run.output_kind)
        run.nodes[spec.output.id] = sink
        bound_observations([*run.nodes.values(), *run.bindings.values()], spec.history.server_events)
        run.graph.add_node(source)
        for upstream, downstream in zip([source, *middles], [*middles, sink]):
            run.graph.add_edge(upstream, downstream)
        return run
    except BaseException:
        await run.close()
        raise
