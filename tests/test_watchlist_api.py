"""HTTP/SSE acceptance tests, including real graph + fake Jev transport."""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import httpx
import pytest
import uvicorn

from vectraflow.watchlist.api import create_app
from vectraflow.watchlist.engine import Settings, reduce_event


@asynccontextmanager
async def server(settings=None):
    app = create_app(settings or Settings())
    ready = asyncio.Event()

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            ready.set()

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    instance = Server(uvicorn.Config(app, log_level="error", access_log=False))
    task = asyncio.create_task(instance.serve(sockets=[sock]))
    try:
        await asyncio.wait_for(ready.wait(), 90)
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
            yield client, app.state.manager
    finally:
        await app.state.manager.close()
        instance.should_exit = True
        await asyncio.wait_for(task, 10)
        sock.close()


async def sse(response):
    response.raise_for_status()
    async for line in response.aiter_lines():
        if line.startswith("data: "):
            yield json.loads(line[6:])


@pytest.mark.asyncio
async def test_recorded_http_live_replacement_and_snapshot_prefix():
    async with server() as (client, manager):
        created = await client.post("/runs", json={"replay_speed": 50})
        assert created.status_code == 202
        initial = created.json()
        run_id = initial["run_id"]
        snapshots, events, replaced = [], [], False
        previous = []
        async with client.stream("GET", f"/runs/{run_id}/events") as response:
            async for event in sse(response):
                events.append(event)
                if event["type"] == "ranking_update":
                    ids = [x["article_id"] for x in event["data"]["items"]]
                    if set(previous) - set(ids):
                        replaced = True
                        assert event["data"]["before_source_eof"]
                        snapshot = (await client.get(f"/runs/{run_id}")).json()
                        assert snapshot["status"] == "running"
                        assert snapshot["counts"]["arrivals"] < 100
                        snapshots.append(snapshot)
                    previous = ids
        assert replaced
        assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
        state = deepcopy(initial)
        for event in events:
            if event["seq"] > initial["seq"]:
                reduce_event(state, event)
            for snapshot in snapshots:
                if snapshot["seq"] == state["seq"]:
                    assert state == snapshot
        final = (await client.get(f"/runs/{run_id}")).json()
        assert final == state and final["status"] == "completed"
        assert final["counts"]["arrivals"] == final["counts"]["decisions"] == 100
        assert final["provenance"]["execution"] == "recorded"
        assert final["provenance"]["inference_requests_this_run"] == 0
        assert [x["article_id"] for x in final["watchlists"]["cuba-us"]["items"]] == ["fixture:2", "fixture:4", "fixture:1"]
        # Replay must preserve original captured data, rather than rerank it.
        replayed = [e for e in events if e["type"] in {"article", "decision", "ranking_update"}]
        for original, actual in zip(manager.capture["events"], replayed):
            assert actual["type"] == original["type"]
            assert {k: v for k, v in actual["data"].items() if k != "captured_elapsed_s"} == original["data"]


@pytest.mark.asyncio
async def test_recorded_cancel_conflict_and_cursor_reconnect():
    async with server() as (client, manager):
        run = (await client.post("/runs", json={"replay_speed": .1})).json()
        rid = run["run_id"]
        assert (await client.post("/runs", json={})).status_code == 409
        async with client.stream("GET", f"/runs/{rid}/events") as response:
            async for event in sse(response):
                if event["type"] == "article":
                    break
        stopped = (await client.delete(f"/runs/{rid}")).json()
        assert stopped["status"] == "cancelled"
        assert stopped["counts"]["arrivals"] < 100
        cursor = event["seq"]
        async with client.stream("GET", f"/runs/{rid}/events", headers={"Last-Event-ID": f"{rid}:{cursor}"}) as response:
            remaining = [e async for e in sse(response)]
        assert remaining[0]["seq"] == cursor + 1
        assert remaining[-1]["type"] == "cancelled"
        assert (await client.get(f"/runs/{rid}/events?after=9999")).status_code == 422
        assert (await client.get(f"/runs/{rid}/events", headers={"Last-Event-ID": "other:1"})).status_code == 422
        assert (await client.delete(f"/runs/{rid}")).json() == stopped
        assert manager.active.task.done()


@pytest.mark.asyncio
async def test_validation_and_fixed_recorded_configuration():
    async with server() as (client, _):
        for body in [{"k": 1}, {"eligibility_threshold": .7}, {"replay_speed": 0},
                     {"mode": "live"}, {"mode": "fake"}, {"jev_url": "private"},
                     {"k": True}, {"questions": []}]:
            assert (await client.post("/runs", json=body)).status_code == 422
        assert (await client.get("/presets")).json()["default_mode"] == "recorded"


@pytest.mark.asyncio
async def test_fake_pipeline_custom_query_and_fresh_heap_per_run():
    async with server(Settings(enable_fake=True)) as (client, manager):
        assert "vectraflow.watchlist.live" in sys.modules
        body = {"mode": "fake", "k": 1, "replay_speed": 100,
                "questions": [{"id": "test", "name": "Development only", "question": "Relevant?"}]}
        for _ in range(2):
            run = (await client.post("/runs", json=body)).json()
            assert run["watchlists"] == {"test": {"revision": 0, "items": []}}
            async with client.stream("GET", f"/runs/{run['run_id']}/events") as response:
                events = [e async for e in sse(response)]
            assert events[-1]["type"] == "completed"
            updates = [e for e in events if e["type"] == "ranking_update"]
            assert len(updates) > 1 and updates[0]["data"]["revision"] == 1
            assert any(e["data"]["before_source_eof"] for e in updates[1:])
            assert manager.active.state["provenance"]["synthetic_decisions"]


def factory_with_transport(endpoint):
    async def factory():
        from vectraflow.model.jev import create_jev_client
        client = create_jev_client("fixture", "http://private-inference.invalid", api_key="test-private-key")
        headers = dict(client._http_client.headers)
        await client._http_client.aclose()
        client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(endpoint), headers=headers)
        return client
    return factory


@pytest.mark.asyncio
async def test_error_visible_before_cancel_and_provider_secrets_stay_private():
    waiting = asyncio.Event()

    async def endpoint(request):
        assert request.headers["authorization"] == "Bearer test-private-key"
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"models": [{"name": "fixture", "run": "pin",
                                                        "url": "private-inference.invalid", "key": "test-private-key"}]})
        payload = json.loads(request.content)
        if payload["questions"]["q"]["instructions"] == "Fail?":
            return httpx.Response(503, text="private-inference.invalid test-private-key")
        await waiting.wait()
        return httpx.Response(200, json={"answers": {"q": {"noul": .9}}})

    settings = Settings(jev_url="http://private-inference.invalid", jev_model="fixture",
                        expected_checkpoint="pin", client_factory=factory_with_transport(endpoint))
    async with server(settings) as (client, manager):
        run = (await client.post("/runs", json={"mode": "live", "replay_speed": 1, "questions": [
            {"id": "fail", "name": "Fails", "question": "Fail?"},
            {"id": "wait", "name": "Pending", "question": "Wait?"}]})).json()
        rid = run["run_id"]
        observed = []
        async with client.stream("GET", f"/runs/{rid}/events") as response:
            async for event in sse(response):
                observed.append(event)
                if event["type"] == "decision" and event["data"]["outcome"] == "error":
                    failed_seq = event["seq"]
                    stopped = (await client.delete(f"/runs/{rid}")).json()
                    break
        assert stopped["status"] == "failed"
        assert stopped["terminal"]["code"] == "cancelled_after_inference_error"
        assert stopped["counts"]["inference_errors"] == 1
        assert stopped["watchlists"]["fail"]["items"] == []
        assert manager.active.task.done()
        public = json.dumps(manager.active.events) + json.dumps(stopped) + json.dumps((await client.get("/presets")).json())
        assert "private-inference.invalid" not in public and "test-private-key" not in public
        assert any(e["seq"] == failed_seq for e in manager.active.events)
        assert not [e for e in manager.active.events if e["type"] == "completed"]


@pytest.mark.asyncio
async def test_failure_is_not_successful_zero_score_and_checkpoint_is_checked():
    for mismatch in [True, False]:
        async def endpoint(request):
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"models": [{"name": "fixture", "run": "wrong" if mismatch else "pin"}]})
            return httpx.Response(200, json={"answers": {"q": {"noul": -1}}})

        settings = Settings(jev_url="http://private-inference.invalid", jev_model="fixture",
                            expected_checkpoint="pin", client_factory=factory_with_transport(endpoint))
        async with server(settings) as (client, _):
            run = (await client.post("/runs", json={"mode": "live", "replay_speed": 1000})).json()
            async with client.stream("GET", f"/runs/{run['run_id']}/events") as response:
                events = [e async for e in sse(response)]
            assert events[-1]["type"] == "failed"
            assert not [e for e in events if e["type"] == "ranking_update"]
            errors = [e for e in events if e["type"] == "decision" and e["data"]["outcome"] == "error"]
            assert bool(errors) != mismatch
            assert events[-1]["data"]["code"] == ("checkpoint_mismatch" if mismatch else "inference_failed")


def test_recorded_app_does_not_import_ml_stack():
    result = subprocess.run([sys.executable, "-c", "from vectraflow.watchlist.api import create_app; import sys; create_app(); assert 'torch' not in sys.modules; assert 'vectraflow.watchlist.live' not in sys.modules"],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
async def test_recorded_failure_fixture_is_not_overwritten_by_completion(tmp_path):
    """An explicitly synthetic test fixture exercises captured terminal errors."""
    from vectraflow.watchlist.engine import DATA
    recording = json.loads(Path(os.environ["VECTRAFLOW_W2E_CAPTURE"]).read_text())
    recording["provenance"]["capture_id"] = "synthetic-test-fixture-only"
    arrival = deepcopy(next(x for x in recording["events"] if x["type"] == "article"))
    decision = deepcopy(next(x for x in recording["events"] if x["type"] == "decision"))
    arrival["at_s"] = decision["at_s"] = 0
    decision["data"].update(outcome="error", score=None, error_code="inference_failed")
    recording["events"] = [arrival, decision, {"at_s": 0, "type": "failed", "data": {
        "code": "inference_failed", "counts": {"arrivals": 1, "decisions": 1,
                                                  "inference_errors": 1, "ranking_updates": 0}}}]
    path = tmp_path / "failure.json"
    path.write_text(json.dumps(recording))
    async with server(Settings(capture_path=path)) as (client, _):
        run = (await client.post("/runs", json={})).json()
        async with client.stream("GET", f"/runs/{run['run_id']}/events") as response:
            events = [e async for e in sse(response)]
        assert events[-1]["type"] == "failed"
        assert not [e for e in events if e["type"] == "completed"]
        snapshot = (await client.get(f"/runs/{run['run_id']}")).json()
        assert snapshot["counts"]["inference_errors"] == 1


@pytest.mark.asyncio
async def test_concurrent_cancellations_do_not_interrupt_owned_cleanup():
    waiting = asyncio.Event()

    async def endpoint(request):
        await waiting.wait()
        return httpx.Response(200, json={"answers": {"q": {"noul": .9}}})

    settings = Settings(enable_fake=True, client_factory=factory_with_transport(endpoint))
    async with server(settings) as (client, manager):
        run = (await client.post("/runs", json={"mode": "fake", "replay_speed": 1})).json()
        rid = run["run_id"]
        async with client.stream("GET", f"/runs/{rid}/events") as response:
            async for event in sse(response):
                if event["type"] == "article":
                    break
        first, second = await asyncio.gather(client.delete(f"/runs/{rid}"), client.delete(f"/runs/{rid}"))
        assert first.json() == second.json()
        assert first.json()["status"] == "cancelled"
        assert manager.active.task.done()
