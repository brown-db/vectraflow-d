"""One active bounded run, common event log/reducer, no web framework imports."""

import asyncio
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Callable
from uuid import uuid4

from .schema import RunRequest, SCHEMA_VERSION

DATA = Path(__file__).with_name("data") / "w2e_cuba_capture.json"
TERMINAL = {"completed", "failed", "cancelled"}


@dataclass
class Settings:
    capture_path: Path = field(default_factory=lambda: Path(os.environ.get("VECTRAFLOW_W2E_CAPTURE", str(DATA))))
    jev_url: str | None = field(default=None, repr=False)
    jev_api_key: str | None = field(default=None, repr=False)
    jev_model: str = "kev-latest"
    expected_checkpoint: str | None = None
    provider_revision: str | None = None
    enable_fake: bool = False
    request_timeout_s: float = 60
    max_run_s: float = 1800
    retained_runs: int = 8
    # Test/server injection only, never accepted from a browser.
    client_factory: Callable | None = field(default=None, repr=False)
    generative_url: str | None = field(default=None, repr=False)
    generative_client_factory: Callable | None = field(default=None, repr=False)
    embedding_url: str | None = field(default=None, repr=False)
    embedding_client_factory: Callable | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls):
        return cls(embedding_url=os.environ.get("STUDIO_EMBEDDING_URL"),
                   generative_url=os.environ.get("STUDIO_GENERATIVE_URL"),
                   jev_url=os.environ.get("WATCHLIST_JEV_URL"),
                   jev_api_key=os.environ.get("WATCHLIST_JEV_API_KEY"),
                   jev_model=os.environ.get("WATCHLIST_JEV_MODEL", "kev-latest"),
                   expected_checkpoint=os.environ.get("WATCHLIST_EXPECTED_CHECKPOINT"),
                   provider_revision=os.environ.get("WATCHLIST_PROVIDER_REVISION"),
                   enable_fake=os.environ.get("WATCHLIST_ENABLE_FAKE") == "1")


class RunFailure(Exception):
    """Only static public codes; provider messages may contain private URLs."""


def reduce_event(state, event):
    """Same deterministic state transition for recorded/live events and clients."""
    kind, data = event["type"], event["data"]
    state["seq"] = event["seq"]
    if kind == "run_started":
        state["status"] = "running"
        state["provenance"] = data["provenance"]
    elif kind == "article":
        article = data["article"]
        state["articles"][article["id"]] = article
        state["counts"]["arrivals"] += 1
    elif kind == "decision":
        state["counts"]["decisions"] += 1
        state["counts"]["inference_errors"] += int(data["outcome"] == "error")
    elif kind == "ranking_update":
        state["watchlists"][data["query_id"]] = {
            "revision": data["revision"], "items": data["items"]}
        state["counts"]["ranking_updates"] += 1
    elif kind in {"completed", "failed", "cancelled"}:
        state["status"] = kind
        state["terminal"] = data


class Run:
    def __init__(self, request, total_articles):
        self.id = str(uuid4())
        self.request = request
        self.events = []
        self.changed = asyncio.Event()
        self.task = None
        self.cancel_requested = False
        self.started = time.monotonic()
        self.state = {
            "schema_version": SCHEMA_VERSION, "run_id": self.id, "mode": request.mode,
            "status": "created", "seq": 0, "config": request.model_dump(),
            "total_articles": total_articles, "provenance": None, "articles": {},
            "semantics": {"retention": "best matching since run start; no expiry",
                          "reset": "fresh operator for each run", "score": "model answer score, not calibrated confidence"},
            "watchlists": {q.id: {"revision": 0, "items": []} for q in request.questions},
            "counts": {"arrivals": 0, "decisions": 0, "inference_errors": 0, "ranking_updates": 0},
            "terminal": None,
        }
        self.publish("run_created", {"config": request.model_dump(), "total_articles": total_articles})

    def publish(self, kind, data):
        # No await between append and reducer: snapshot(seq) is an atomic prefix.
        event = {"schema_version": SCHEMA_VERSION, "run_id": self.id,
                 "mode": self.request.mode, "seq": len(self.events) + 1,
                 "type": kind, "emitted_at": datetime.now(timezone.utc).isoformat(),
                 "elapsed_s": time.monotonic() - self.started, "data": deepcopy(data)}
        json.dumps(event, allow_nan=False)
        self.events.append(event)
        reduce_event(self.state, event)
        changed, self.changed = self.changed, asyncio.Event()
        changed.set()
        return event

    def snapshot(self):
        return deepcopy(self.state)

    @property
    def terminal(self):
        return self.state["status"] in TERMINAL


class RunManager:
    def __init__(self, settings):
        self.settings = settings
        if not settings.capture_path.is_file():
            raise ValueError("Watchlist capture is not distributed. Set VECTRAFLOW_W2E_CAPTURE to your own local watchlist.v1 recording; see docs/datasets.md.")
        raw = settings.capture_path.read_bytes()
        self.capture = json.loads(raw)
        if self.capture.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported recording schema")
        self.capture_hash = hashlib.sha256(raw).hexdigest()
        self.runs = OrderedDict()
        self.active = None

    def create(self, request):
        if self.active and self.active.task and not self.active.task.done():
            raise RunFailure("run_already_active")
        if request.mode == "recorded":
            actual = request.model_dump(exclude={"mode", "replay_speed"})
            if actual != self.capture["config"]:
                raise RunFailure("recorded_query_is_fixed")
        elif request.mode == "live" and not self.settings.jev_url:
            raise RunFailure("live_endpoint_not_configured")
        elif request.mode == "fake" and not self.settings.enable_fake:
            raise RunFailure("fake_mode_disabled")
        run = Run(request, len(self.capture["articles"]))
        self.runs[run.id] = run
        while len(self.runs) > self.settings.retained_runs:
            self.runs.popitem(last=False)
        self.active = run
        run.task = asyncio.create_task(self._drive(run), name=f"watchlist-{run.id}")
        return run

    async def _drive(self, run):
        try:
            async with asyncio.timeout(self.settings.max_run_s):
                if run.request.mode == "recorded":
                    await self._recorded(run)
                else:
                    from .live import execute_live
                    await execute_live(run, self.settings, self.capture["articles"])
            if not run.terminal:
                if run.state["counts"]["inference_errors"]:
                    raise RunFailure("inference_failed")
                run.publish("completed", {"counts": deepcopy(run.state["counts"])})
        except asyncio.CancelledError:
            failed = bool(run.state["counts"]["inference_errors"])
            run.publish("failed" if failed else "cancelled", {
                "code": "cancelled_after_inference_error" if failed else "cancelled",
                "counts": deepcopy(run.state["counts"])})
        except Exception as exc:
            code = str(exc) if isinstance(exc, RunFailure) else (
                "run_timeout" if isinstance(exc, TimeoutError) else "execution_failed")
            run.publish("failed", {"code": code, "counts": deepcopy(run.state["counts"])})

    async def _recorded(self, run):
        run.publish("run_started", {"provenance": {
            **self.capture["provenance"], "execution": "recorded",
            "capture_sha256": self.capture_hash, "inference_requests_this_run": 0,
            "timing": "captured execution timings; playback timing is separate"}})
        start = time.monotonic()
        for item in self.capture["events"]:
            delay = item["at_s"] / run.request.replay_speed - (time.monotonic() - start)
            if delay > 0:
                await asyncio.sleep(delay)
            run.publish(item["type"], {**item["data"], "captured_elapsed_s": item["at_s"]})
            if run.terminal:
                break

    async def cancel(self, run):
        if run.task:
            if not run.task.done() and not run.cancel_requested:
                run.cancel_requested = True
                run.task.cancel()
            try:
                # Repeated DELETEs/client disconnects must not interrupt cleanup.
                await asyncio.shield(run.task)
            except asyncio.CancelledError:
                if not run.task.done():
                    raise
            # Task can be cancelled before _drive gets its first turn.
            if not run.terminal:
                run.publish("cancelled", {"code": "cancelled", "counts": deepcopy(run.state["counts"])})
        return run.snapshot()

    async def close(self):
        if self.active:
            await self.cancel(self.active)
