"""Local ASGI API. Default recorded mode imports no ML/inference stack."""

import asyncio
from contextlib import asynccontextmanager
import json

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import StreamingResponse

from .engine import RunFailure, RunManager, Settings
from .schema import RunRequest


def create_app(settings=None):
    manager = RunManager(settings or Settings.from_env())

    @asynccontextmanager
    async def lifespan(app):
        try:
            # Import before accepting HTTP: cold ML imports block the event loop
            # and can expire an accepted keep-alive connection. Recorded-only
            # servers never load this stack or contact an inference provider.
            if manager.settings.jev_url or manager.settings.enable_fake:
                from . import live  # noqa: F401
            yield
        finally:
            await manager.close()

    app = FastAPI(title="VectraFlow Watchlist", version="1", lifespan=lifespan)
    app.state.manager = manager

    def get_run(run_id):
        if run_id not in manager.runs:
            raise HTTPException(404, "run_not_retained")
        return manager.runs[run_id]

    @app.get("/presets")
    async def presets():
        return {"default_mode": "recorded", "recorded_config": manager.capture["config"],
                "capture_id": manager.capture["provenance"]["capture_id"],
                "modes": ["recorded"] + (["live"] if manager.settings.jev_url else []) + (
                    ["fake"] if manager.settings.enable_fake else [])}

    @app.post("/runs", status_code=202)
    async def create_run(request: RunRequest):
        try:
            return manager.create(request).snapshot()
        except RunFailure as exc:
            code = str(exc)
            raise HTTPException(409 if code == "run_already_active" else 422, code) from None

    @app.get("/runs/{run_id}")
    async def status(run_id: str):
        return get_run(run_id).snapshot()

    @app.delete("/runs/{run_id}")
    async def cancel(run_id: str):
        return await manager.cancel(get_run(run_id))

    @app.get("/runs/{run_id}/events")
    async def events(run_id: str, after: int = Query(0, ge=0),
                     last_event_id: str | None = Header(None)):
        run = get_run(run_id)
        if last_event_id:
            try:
                previous_run, sequence = last_event_id.rsplit(":", 1)
                cursor = int(sequence)
                if previous_run != run_id or cursor < 0 or (after and after != cursor):
                    raise ValueError()
                after = cursor
            except ValueError:
                raise HTTPException(422, "invalid_event_cursor") from None
        if after > len(run.events):
            raise HTTPException(422, "event_cursor_ahead_of_run")

        async def stream():
            cursor = after
            while True:
                pending, changed = run.events[cursor:], run.changed
                for event in pending:
                    cursor = event["seq"]
                    yield (f"id: {run.id}:{cursor}\nevent: {event['type']}\n"
                           f"data: {json.dumps(event, ensure_ascii=False, allow_nan=False)}\n\n")
                if run.terminal and cursor == len(run.events):
                    break
                if not pending:
                    try:
                        await asyncio.wait_for(changed.wait(), timeout=15)
                    except TimeoutError:
                        yield ": heartbeat\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app
