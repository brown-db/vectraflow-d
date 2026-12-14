"""Studio HTTP contract over the real graph; inference stays explicitly fake."""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json

import httpx
import pytest

from vectraflow.pipeline.api import create_app, Record
from vectraflow.pipeline.spec import executable_plan
from vectraflow.pipeline.runtime import Trace
from vectraflow.watchlist.engine import Settings
from tests.test_pipeline_contract import example, endpoint_settings


@asynccontextmanager
async def client(settings=None):
    app = create_app(settings or Settings())
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as http:
            yield http, app.state.manager


async def validate(http, spec):
    response = await http.post("/api/validate", json={"spec": spec})
    assert response.status_code == 200, response.text
    return response.json()


async def start(http, spec, validation=None):
    validation = validation or await validate(http, spec)
    response = await http.post("/api/runs", json={"validation_id": validation["validation_id"], "spec": spec})
    assert response.status_code == 202, response.text
    return response.json()


@pytest.mark.asyncio
async def test_examples_schema_capabilities_and_readable_errors():
    async with client() as (http, manager):
        assert (await http.get("/")).status_code == 200
        assert (await http.get("/qa.py")).status_code == 404
        schema = (await http.get("/api/schema")).json()
        assert schema["properties"]["schema_version"]["const"] == "pipeline.v2"
        examples = (await http.get("/api/examples")).json()
        assert {e["id"] for e in examples} == {"w2e_watchlist", "mide_windows", "w2e_filter", "mide_aggregate", "w2e_map", "w2e_groups", "w2e_retrieval", "w2e_mide_join", "rss_news", "bluesky_posts"}
        catalog = (await http.get("/api/catalog")).json()
        assert catalog["live_configured"] is False
        assert catalog["compositions"] == [["sem_join"], ["cts_filter"], ["cts_filter", "sem_window", "cts_topk"], ["sem_group_by"], ["sem_map"], ["sem_filter"], ["sem_topk"], ["sem_window", "sem_topk"], ["sem_window", "sem_agg"]]
        assert catalog["operators"]["sem_topk"]["requires"] == ["decision.noul"]
        spec = example()
        spec["steps"][0]["params"]["k"] = True
        response = await http.post("/api/validate", json={"spec": spec})
        assert response.status_code == 422
        errors = response.json()["detail"]["errors"]
        assert any("params.landmark.k" in e["path"] for e in errors)
        assert all("input" not in e for e in errors)
        assert not manager.runs


@pytest.mark.asyncio
async def test_revalidation_and_stale_receipts_cannot_execute_changed_drafts():
    async with client() as (http, manager):
        spec = example()
        first = await validate(http, spec)
        changed = deepcopy(spec)
        changed["steps"][0]["params"]["k"] = 1
        response = await http.post("/api/runs", json={"validation_id": first["validation_id"], "spec": changed})
        assert response.status_code == 409
        assert response.json()["detail"] == "draft_changed_revalidate"
        second = await validate(http, changed)
        assert second["plan"]["spec_sha256"] != first["plan"]["spec_sha256"]
        assert second["plan"]["steps"][0]["params"]["k"] == 1
        invalid = deepcopy(changed)
        invalid["steps"][0]["op"] = "unknown"
        response = await http.post("/api/runs", json={"validation_id": second["validation_id"], "spec": invalid})
        assert response.status_code == 422
        assert not manager.runs
        response = await http.post("/api/runs", json={"validation_id": "missing", "spec": changed})
        assert response.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["w2e_watchlist", "mide_windows", "w2e_filter"])
async def test_run_snapshot_sse_prefixes_and_real_runtime_bindings(name):
    spec = example(name)
    cfg, _ = endpoint_settings(spec)
    async with client(cfg) as (http, manager):
        created = await start(http, spec)
        run_id = created["run_id"]
        prefix = (await http.get(f"/api/runs/{run_id}")).json()
        assert prefix["seq"] == len(prefix["events"])
        await manager.active.task
        snapshot = (await http.get(f"/api/runs/{run_id}")).json()
        assert snapshot["status"] == "completed" and snapshot["cleanup_complete"]
        assert snapshot["counts"]["arrivals"] == 6
        assert snapshot["events"][:prefix["seq"]] == prefix["events"]
        assert len(manager.active.materialized.graph.nodes) == 3
        completed = next(e for e in snapshot["events"] if e["type"] == "completed")
        assert [b["graph_operator_id"] for b in completed["data"]["runtime_bindings"]] == ["0001", "0002", "0003"]
        response = await http.get(f"/api/runs/{run_id}/events", params={"after": 4})
        frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert frames == snapshot["events"][4:]
        assert f"id: {run_id}:5" in response.text
        response2 = await http.get(f"/api/runs/{run_id}/events", headers={"Last-Event-ID": f"{run_id}:4"})
        assert response.text == response2.text
        assert (await http.get(f"/api/runs/{run_id}/events?after=999999")).status_code == 422
        assert (await http.get(f"/api/runs/{run_id}/events", headers={"Last-Event-ID": "other:4"})).status_code == 422
        assert "http://fixture" not in json.dumps(snapshot)
        assert snapshot["provenance"]["synthetic_decisions"]
        if name == "mide_windows":
            assert snapshot["plan"]["steps"][0]["binding"]["node_id"] == snapshot["plan"]["steps"][1]["binding"]["node_id"]
            assert snapshot["steps"]["stories"]["event_types"]["window_closed"] > 0
            assert "window_closed" not in snapshot["steps"]["important"]["event_types"]
        elif name == "w2e_filter":
            assert snapshot["steps"]["cuba_filter"]["event_types"]["filter_result"] == 6
            assert snapshot["steps"]["results"]["event_types"]["output"] == 3
            assert not snapshot["watchlists"] and not snapshot["windows"]
        else:
            assert snapshot["counts"]["ranking_updates"] > 0


@pytest.mark.asyncio
async def test_single_active_run_and_clean_cancellation():
    spec = example()
    spec["source"].update(count=50, arrival_rate=1.0)
    async with client() as (http, manager):
        receipt = await validate(http, spec)
        created = await start(http, spec, receipt)
        busy = await http.post("/api/runs", json={"validation_id": receipt["validation_id"], "spec": spec})
        assert busy.status_code == 409
        response = await http.delete(f"/api/runs/{created['run_id']}")
        stopped = response.json()
        assert stopped["status"] == "cancelled" and stopped["cleanup_complete"]
        assert manager.active.task.done()
        assert stopped["counts"]["arrivals"] < 50
        if manager.active.materialized:
            assert all(op._task is None or op._task.done() for op in manager.active.materialized.nodes.values())
            assert all(c._http_client.is_closed for c in manager.active.materialized.clients.values())
        assert (await http.delete(f"/api/runs/{created['run_id']}")).json() == stopped


@pytest.mark.asyncio
async def test_cancel_before_first_task_turn_has_a_complete_lifecycle():
    async with client() as (http, manager):
        spec = example()
        receipt = manager.validate(spec)
        run = manager.start(receipt["validation_id"], spec)
        stopped = await manager.cancel(run)
        assert [e["type"] for e in stopped["events"]] == ["run_created", "cancelled", "cleanup_complete"]
        assert stopped["cleanup_complete"]


@pytest.mark.asyncio
async def test_error_visibility_survives_cancel_and_export_without_endpoint_leaks():
    spec = example()
    cfg, _ = endpoint_settings(spec, fail="all")
    async with client(cfg) as (http, manager):
        created = await start(http, spec)
        await manager.active.task
        response = await http.delete(f"/api/runs/{created['run_id']}")
        snapshot = response.json()
        assert snapshot["status"] == "failed" and snapshot["cleanup_complete"]
        assert snapshot["counts"]["inference_errors"] > 0
        assert not snapshot["watchlists"] and snapshot["errors"]
        assert any(e["type"] == "decision" and e["data"].get("outcome") == "error" for e in snapshot["events"])
        assert "http://fixture" not in response.text


@pytest.mark.asyncio
async def test_live_execution_is_explicitly_disabled_without_server_configuration():
    spec = example()
    spec["models"]["decision"] = {"backend": "jev", "model": "kev-latest", "checkpoint": "expected"}
    async with client() as (http, manager):
        receipt = await validate(http, spec)
        assert receipt["can_run"] is False
        response = await http.post("/api/runs", json={"validation_id": receipt["validation_id"], "spec": spec})
        assert response.status_code == 422 and not manager.runs
        spec["source"]["offset"] = 1000000
        assert (await http.post("/api/validate", json={"spec": spec})).status_code == 422


def test_unknown_typed_payloads_keep_generic_lineage_and_timing():
    plan = executable_plan(example())
    record = Record(plan)
    trace = Trace(plan, callback=record.accept)
    trace.id = record.id
    payload = {"group_id": "story-7", "members": ["input-1"], "label": "Diplomatic visit"}
    trace.emit("group_updated", payload, "cuba_watch", lineage={"input_ids": ["input-1"]}, timing={"processing_s": .2})
    snapshot = record.snapshot()
    assert snapshot["events"][0]["data"] == payload
    assert snapshot["steps"]["cuba_watch"]["event_types"] == {"group_updated": 1}
    assert snapshot["steps"]["cuba_watch"]["timing"]["processing_s"]["mean"] == .2
    assert not snapshot["windows"] and not snapshot["watchlists"]
