"""Local Studio API: validated drafts, one owned graph, consistent trace prefixes."""

import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, ValidationError

from .catalog import OPERATORS, COMPOSITIONS
from .spec import PipelineSpec, executable_plan
from .history import History
from vectraflow.watchlist.engine import Settings

ROOT = Path(__file__).resolve().parents[3]
TERMINAL = {"completed", "failed", "cancelled"}


def validation_errors(exc):
    return [{"path": ".".join(str(x) for x in e["loc"]) or "$",
             "code": e["type"], "message": e["msg"]}
            for e in exc.errors(include_input=False, include_url=False)]


class Record:
    def __init__(self, plan):
        self.id, self.plan = str(uuid4()), deepcopy(plan)
        self.history = History(plan)
        self.events, self.task = self.history.events, None
        self.status, self.cleaned = "created", False
        self.started = time.monotonic()
        self.changed = asyncio.Event()
        self.materialized = None
        self.cancel_requested = False

    def accept(self, event):
        if event["run_id"] != self.id or event["seq"] != self.history.seq + 1:
            raise ValueError("invalid internal event sequence")
        self.history.accept(event)
        kind = event["type"]
        if kind == "run_started":
            self.status = "running"
        elif kind in TERMINAL:
            self.status = kind
        elif kind == "cleanup_complete":
            self.cleaned = True
        changed, self.changed = self.changed, asyncio.Event()
        changed.set()

    def emit(self, kind, data):
        self.accept({"schema_version": "pipeline.events.v1", "run_id": self.id,
                     "seq": self.history.seq + 1, "type": kind, "step_id": None,
                     "elapsed_s": time.monotonic() - self.started,
                     "emitted_at": datetime.now(timezone.utc).isoformat(),
                     "lineage": {"input_ids": []}, "timing": {}, "data": data})

    def snapshot(self):
        # No await: cumulative state and retained tail share the same sequence.
        return self.history.snapshot(self.id)


class Manager:
    def __init__(self, settings):
        self.settings, self.runs, self.validations = settings, OrderedDict(), OrderedDict()
        self.active = None

    def validate(self, raw):
        from .runtime import load_source
        try:
            spec = PipelineSpec.model_validate(raw)
            load_source(spec.source)
            if spec.right_source:
                load_source(spec.right_source)
        except ValidationError as exc:
            raise HTTPException(422, {"code": "invalid_pipeline", "errors": validation_errors(exc)}) from None
        except (ValueError, OSError):
            raise HTTPException(422, {"code": "invalid_source", "errors": [{"path": "source", "message": "Source unavailable or requested slice is incomplete. Supply local dataset inputs as described in docs/datasets.md."}]}) from None
        plan = executable_plan(spec)
        token = str(uuid4())
        self.validations[token] = plan
        while len(self.validations) > 32:
            self.validations.popitem(last=False)
        configured = all(m.backend == "fake" or
                         (m.backend == "jev" and bool(self.settings.jev_url)) or
                         (m.backend == "generative" and bool(self.settings.generative_url)) or
                         (m.backend == "embedding" and bool(self.settings.embedding_url))
                         for m in spec.models.values())
        return {"validation_id": token, "plan": deepcopy(plan), "can_run": configured,
                "reason": None if configured else (
                    "Live inference needs server-side Jev configuration. No fallback is enabled."
                    if any(m.backend == "jev" for m in spec.models.values()) and not self.settings.jev_url else
                    "Live inference needs server-side embedding configuration. No fallback is enabled."
                    if any(m.backend == "embedding" for m in spec.models.values()) and not self.settings.embedding_url else
                    "Live inference needs server-side generative configuration. No fallback is enabled.")}

    def start(self, validation_id, raw):
        expected = self.validations.get(validation_id)
        if expected is None:
            raise HTTPException(409, "validation_missing_or_expired")
        try:
            actual = executable_plan(raw)
        except ValidationError as exc:
            raise HTTPException(422, {"code": "invalid_pipeline", "errors": validation_errors(exc)}) from None
        if actual != expected:
            raise HTTPException(409, "draft_changed_revalidate")
        if any(m["backend"] == "jev" for m in actual["spec"]["models"].values()) and not self.settings.jev_url:
            raise HTTPException(422, "live_endpoint_not_configured")
        if any(m["backend"] == "generative" for m in actual["spec"]["models"].values()) and not self.settings.generative_url:
            raise HTTPException(422, "generative_endpoint_not_configured")
        if any(m["backend"] == "embedding" for m in actual["spec"]["models"].values()) and not self.settings.embedding_url:
            raise HTTPException(422, "embedding_endpoint_not_configured")
        if self.active and self.active.task and not self.active.task.done():
            raise HTTPException(409, "run_already_active")
        run = Record(actual)
        self.runs[run.id] = run
        while len(self.runs) > 4:
            self.runs.popitem(last=False)
        self.active = run
        run.task = asyncio.create_task(self.drive(run), name=f"pipeline-{run.id}")
        return run

    async def drive(self, run):
        from .runtime import materialize
        try:
            run.materialized = await materialize(run.plan["spec"], settings=self.settings, on_event=run.accept)
            run.materialized.trace.id = run.id
            run.materialized.trace.started = run.started
            await run.materialized.execute()
        except asyncio.CancelledError:
            if run.status not in TERMINAL:
                self.finish_interrupted(run, "cancelled", "cancelled")
        except Exception:
            if run.status not in TERMINAL:
                self.finish_interrupted(run, "failed", "materialization_failed")
        finally:
            run.emit("cleanup_complete", {"status": run.status})

    def finish_interrupted(self, run, status, code):
        if not run.events:
            run.emit("run_created", {"plan": run.plan})
        run.emit(status, {"code": code})

    async def cancel(self, run):
        if run.task and not run.task.done() and not run.cancel_requested:
            run.cancel_requested = True
            run.task.cancel()
        if run.task:
            try:
                await asyncio.shield(run.task)
            except asyncio.CancelledError:
                if not run.task.done():
                    raise
        # Cancellation can precede the task's first instruction.
        if run.status not in TERMINAL:
            self.finish_interrupted(run, "cancelled", "cancelled")
        if not run.cleaned:
            run.emit("cleanup_complete", {"status": run.status})
        return run.snapshot()

    async def close(self):
        if self.active:
            await self.cancel(self.active)


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec: dict


class Start(Draft):
    validation_id: str


def create_app(settings=None, *, recordings_dir=None):
    manager = Manager(settings or Settings.from_env())
    if recordings_dir is None:
        recordings_dir = os.environ.get("STUDIO_RECORDINGS_DIR", ROOT / "examples/recordings")
    recordings_dir = Path(recordings_dir) if recordings_dir is not None else None
    if recordings_dir is not None and not recordings_dir.is_dir():
        recordings_dir = None

    @asynccontextmanager
    async def lifespan(app):
        from . import runtime  # Load cold operator imports before accepting HTTP.
        try:
            yield
        finally:
            await manager.close()

    app = FastAPI(title="VectraFlow Studio · local", version="1", lifespan=lifespan)
    app.state.manager = manager

    @app.exception_handler(RequestValidationError)
    async def request_validation(request, exc):
        return JSONResponse(status_code=422, content={"detail": {"code": "invalid_request", "errors": [
            {"path": ".".join(map(str, e["loc"])), "message": e["msg"], "code": e["type"]} for e in exc.errors()]}})

    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "same_origin_required"}, status_code=403)
        response = await call_next(request)
        # HTML, modules and CSS are served from this editable checkout. Keeping
        # stale assets can leave newly rendered controls without their handlers.
        response.headers["Cache-Control"] = "no-store"
        return response

    def get_run(run_id):
        if run_id not in manager.runs:
            raise HTTPException(404, "run_not_retained")
        return manager.runs[run_id]

    @app.get("/api/schema")
    async def schema():
        return PipelineSpec.model_json_schema()

    @app.get("/api/recordings")
    async def recordings():
        if recordings_dir is None or not (recordings_dir / "manifest.json").is_file():
            return {"schema_version": "pipeline.recordings.v1", "recordings": []}
        try:
            manifest = json.loads((recordings_dir / "manifest.json").read_text())
            if manifest["schema_version"] != "pipeline.recordings.v1" or not isinstance(manifest["recordings"], list):
                raise ValueError()
            return manifest
        except (OSError, ValueError, KeyError):
            raise HTTPException(500, "recording_manifest_unavailable") from None

    @app.get("/api/catalog")
    async def catalog():
        return {"operators": OPERATORS, "compositions": [list(ops) for ops in COMPOSITIONS],
                "composition_rules": ["sem_join with two finite replay sources", "cts_filter with references, optionally followed by sem_window -> cts_topk (closed_window)", "record-preserving sem_filter/sem_map/sem_group_by chains, optionally followed by sem_topk (landmark) or sem_window -> sem_topk (closed_window) or sem_agg"],
                "generative_configured": bool(manager.settings.generative_url),
                "embedding_configured": bool(manager.settings.embedding_url),
                "live_configured": bool(manager.settings.jev_url),
                "default_backend": "fake", "scope": "local, one active run"}

    @app.get("/api/examples")
    async def examples():
        folder = ROOT / "examples/pipelines"
        return [{"id": name, "label": label, "spec": json.loads((folder / f"{name}.json").read_text())}
                for name, label in [("w2e_watchlist", "W2E · semantic top-k (landmark)"), ("mide_windows", "MiDe · semantic windows"),
                                    ("w2e_filter", "W2E · semantic filter (fixed question)"),
                                    ("rss_news", "RSS / Atom · compose filter and top-k"),
                                    ("bluesky_posts", "Bluesky Jetstream · live posts → filter → top-k"),
                                    ("mide_aggregate", "MiDe · window summaries (generative)"),
                                    ("w2e_map", "W2E · structured extraction (generative)"),
                                    ("w2e_groups", "W2E · dynamic topics (generative)"),
                                    ("w2e_retrieval", "W2E · reference retrieval (templates + decisions)"),
                                    ("w2e_mide_join", "W2E × MiDe · finite semantic join (embeddings)")]]

    @app.post("/api/validate")
    async def validate(draft: Draft):
        return manager.validate(draft.spec)

    @app.post("/api/runs", status_code=202)
    async def start(request: Start):
        return manager.start(request.validation_id, request.spec).snapshot()

    @app.get("/api/runs")
    async def retained():
        return {"runs": [{"run_id": r.id, "status": r.status, "seq": r.history.seq, "cleanup_complete": r.cleaned}
                         for r in manager.runs.values()],
                "active_run_id": manager.active.id if manager.active and manager.active.task and not manager.active.task.done() else None}

    @app.get("/api/runs/{run_id}")
    async def snapshot(run_id: str):
        return get_run(run_id).snapshot()

    @app.delete("/api/runs/{run_id}")
    async def cancel(run_id: str):
        return await manager.cancel(get_run(run_id))

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str, after: int = Query(0, ge=0), last_event_id: str | None = Header(None)):
        run = get_run(run_id)
        if last_event_id:
            try:
                identity, value = last_event_id.rsplit(":", 1)
                cursor = int(value)
                if identity != run_id or cursor < 0 or (after and after != cursor):
                    raise ValueError()
                after = cursor
            except ValueError:
                raise HTTPException(422, "invalid_event_cursor") from None
        if after > run.history.seq:
            raise HTTPException(422, "event_cursor_ahead_of_run")

        async def stream():
            cursor = after
            while True:
                changed = run.changed
                if cursor < run.history.metadata()["first_seq"] - 1:
                    snapshot = run.snapshot()
                    cursor = snapshot["seq"]
                    yield f"id: {run.id}:{cursor}\nevent: snapshot\ndata: {json.dumps(snapshot, ensure_ascii=False, allow_nan=False)}\n\n"
                pending = [event for event in run.events if event["seq"] > cursor]
                for event in pending:
                    cursor = event["seq"]
                    yield f"id: {run.id}:{cursor}\nevent: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False, allow_nan=False)}\n\n"
                if run.cleaned and cursor == run.history.seq:
                    break
                if not pending:
                    try:
                        await asyncio.wait_for(changed.wait(), 15)
                    except TimeoutError:
                        yield ": heartbeat\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    app.mount("/shared", StaticFiles(directory=ROOT / "web/shared"), name="shared-design")
    if recordings_dir is not None:
        app.mount("/recordings", StaticFiles(directory=recordings_dir), name="recorded-pipelines")
    app.mount("/", StaticFiles(directory=ROOT / "web/studio/src", html=True), name="studio")
    return app
