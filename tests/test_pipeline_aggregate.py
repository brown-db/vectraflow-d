"""Window aggregate contracts and state/output semantics through the real graph."""

import ast
import asyncio
from copy import deepcopy
import json

import pytest
from pydantic import ValidationError

from vectraflow.op.agg_impl.llm_agg_impl import LLMAggImplBase
from vectraflow.op.window.context import WindowContext, WindowMetadata
from vectraflow.op.window.functions import LLMAggWindowFunction
from vectraflow.pipeline.runtime import materialize
from vectraflow.pipeline.spec import executable_plan
from tests.test_pipeline_contract import example, events
from tests.test_pipeline_contract import endpoint_settings
from tests.test_pipeline_map import settings_fixture, map_step
from tests.test_studio_api import client, validate, start


def spec_fixture(count=5, size=2):
    spec = example("mide_aggregate")
    spec["source"].update(count=count, arrival_rate=5.0)
    spec["steps"][0]["params"].update(threshold=0.0, max_window_size=size)
    spec["models"]["writer"].update(model="fixture-writer", checkpoint="revision-1")
    return spec


def settings(spec, **kwargs):
    return settings_fixture(spec, output=kwargs.pop("output", {"summary": "window summary", "mixed_topics": False}), **kwargs)


@pytest.mark.asyncio
async def test_window_aggregate_clones_state_flushes_partial_and_preserves_lineage(monkeypatch):
    spec = spec_fixture()
    cfg, calls, clients = settings(spec)
    run = await materialize(spec, settings=cfg)
    fn = run.bindings["summarize"]
    assert isinstance(fn.delegate, LLMAggWindowFunction)
    prototype = fn.delegate.llm_agg_impl
    assert isinstance(prototype, LLMAggImplBase)
    clones, clone = [], prototype.clone

    def observe_clone():
        fresh = clone()
        assert fresh.state.get_dataframe().empty
        clones.append(fresh)
        return fresh

    monkeypatch.setattr(prototype, "clone", observe_clone)
    assert len(run.graph.nodes) == 3
    assert run.plan["steps"][0]["binding"]["node_id"] == run.plan["steps"][1]["binding"]["node_id"] == "stories"
    result = await run.execute()
    assert result["status"] == "completed"
    outputs, closed, generated = events(result, "output"), events(result, "window_closed"), events(result, "aggregate_result")
    assert [e["data"]["count"] for e in generated] == [2, 2, 1]
    assert [e["data"]["reason"] for e in closed] == ["size", "size", "eof"]
    assert len(outputs) == len(calls) == len(clones) == 3
    assert prototype.state.get_dataframe().empty
    assert prototype.input_schema == prototype.generator.input_schema == {"text": "str"}
    assert generated[0]["data"]["before_source_eof"]
    for i, (output, aggregate, boundary, fresh, call) in enumerate(zip(outputs, generated, closed, clones, calls)):
        rows = run.rows[2*i:2*i+2]
        ids = [r["input_id"] for r in rows]
        assert output["data"]["kind"] == "window_aggregate"
        assert output["data"]["value"]["value"] == {"summary": "window summary", "mixed_topics": False}
        assert output["lineage"] == {"input_ids": ids, "producer_step_id": "summarize"}
        assert aggregate["step_id"] == "summarize" and boundary["step_id"] == "stories"
        assert aggregate["lineage"]["input_ids"] == ids
        assert output["data"]["value"]["window_id"] == boundary["data"]["window_id"]
        assert fresh.state.get_dataframe()["text"].tolist() == [r["text"] for r in rows]
        assert fresh.generator.model is clients[0]
        prompt = call["messages"][0]["content"]
        projection = ast.literal_eval(prompt.rsplit("**Now, process the following input instances:**", 1)[1].strip())
        assert projection == [{"text": r["text"]} for r in rows]
        assert "_arrivals" not in json.dumps(output) and "__id__" not in json.dumps(output)
        assert len(output["timing"]["arrival_to_emission_s"]) == len(rows)
        assert all(t >= aggregate["timing"]["processing_s"] >= 0 for t in aggregate["timing"]["arrival_to_emission_s"])
    assert clients[0]._http_client.is_closed


@pytest.mark.asyncio
async def test_semantic_cut_and_eof_are_both_aggregated():
    spec = spec_fixture(count=3, size=10)
    spec["steps"][0]["params"]["threshold"] = 1.0
    cfg, calls, _ = settings(spec)
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "completed"
    assert [e["data"]["reason"] for e in events(result, "aggregate_result")] == ["semantic", "semantic", "eof"]
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_map_filter_prefix_composes_with_aggregate_and_bool_inputs():
    spec = spec_fixture()
    tag = map_step("tag", ["text"], {"is_news": "bool"})
    tag["params"]["instruction"] = "Tag each post."
    filtering = example("w2e_filter")["steps"][0]
    filtering.update(id="keep", model="boundary")
    filtering["params"]["threshold"] = 0.0
    spec["steps"] = [tag, filtering, *spec["steps"]]
    spec["steps"][-1]["params"]["input_fields"] = ["is_news", "index"]
    cfg, calls, _ = settings(spec, output=lambda body: {"is_news": True} if "Tag each post." in body["messages"][0]["content"] else
                           {"summary": "only tagged rows", "mixed_topics": False})
    run = await materialize(spec, settings=cfg)
    assert run.plan["steps"][-1]["input_schema"]["is_news"] == "bool"
    assert len(run.graph.nodes) == 5
    result = await run.execute()
    assert result["status"] == "completed"
    assert len(events(result, "map_result")) == 5 and len(events(result, "output")) == 3
    agg_calls = [c for c in calls if "Tag each post." not in c["messages"][0]["content"]]
    assert len(agg_calls) == 3
    assert all("'is_news': True" in c["messages"][0]["content"] for c in agg_calls)
    assert all("'text':" not in c["messages"][0]["content"] for c in agg_calls)


@pytest.mark.asyncio
async def test_all_rejected_stream_has_no_empty_window_or_generation():
    spec = spec_fixture()
    filtering = example("w2e_filter")["steps"][0]
    filtering.update(id="keep", model="boundary")
    filtering["params"]["threshold"] = 1.0
    spec["steps"].insert(0, filtering)
    cfg, calls, _ = settings(spec)
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "completed"
    assert not calls and not events(result, "window_closed") and not events(result, "output")


@pytest.mark.asyncio
@pytest.mark.parametrize("output", [[], [{"summary": "a", "mixed_topics": False}] * 2,
    {"summary": "missing bool"}, {"summary": 1, "mixed_topics": False},
    {"summary": "a", "mixed_topics": "false"}, {"summary": "a", "mixed_topics": False, "extra": 1}])
async def test_invalid_aggregate_is_visible_error_without_summary_output(output):
    spec = spec_fixture()
    cfg, _, _ = settings(spec, output=output)
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "failed"
    assert events(result, "window_closed")
    assert events(result, "aggregate_result")[0]["data"]["outcome"] == "error"
    assert events(result, "operator_error") and not events(result, "output")
    assert result["events"][-1]["data"]["inference_errors"] == 1


@pytest.mark.asyncio
async def test_generation_failure_preserves_prior_successful_windows():
    spec = spec_fixture()
    count = 0
    def response(body):
        nonlocal count
        count += 1
        return {"summary": "first window", "mixed_topics": False} if count == 1 else {"summary": None, "mixed_topics": False}
    cfg, _, clients = settings(spec, output=response)
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "failed"
    assert [e["data"]["outcome"] for e in events(result, "aggregate_result")] == ["generated", "error"]
    assert len(events(result, "output")) == 1
    assert all(c._http_client.is_closed for c in clients)


@pytest.mark.asyncio
async def test_cancel_in_flight_aggregate_retains_prefix_and_cleans_clients():
    spec = spec_fixture()
    active = asyncio.Event()
    cfg, _, clients = settings(spec, block=active)
    run = await materialize(spec, settings=cfg)
    task = asyncio.create_task(run.execute())
    await asyncio.wait_for(active.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert run.trace.events[-1]["type"] == "cancelled"
    assert events({"events": run.trace.events}, "aggregate_result")[-1]["data"]["outcome"] == "cancelled"
    assert all(c._http_client.is_closed for c in clients)
    assert all(op._task is None or op._task.done() for op in run.nodes.values())


@pytest.mark.asyncio
async def test_empty_window_function_does_not_generate_or_emit():
    spec = spec_fixture()
    cfg, calls, _ = settings(spec)
    run = await materialize(spec, settings=cfg)
    fn = run.bindings["summarize"]
    context = WindowContext(WindowMetadata(window_id="empty", start_time=0, end_time=float("inf"), tuple_count=0))
    try:
        assert await fn.process([], context) is None
        assert not calls and not run.trace.events
    finally:
        await run.close()


@pytest.mark.asyncio
async def test_boundary_failure_is_not_a_successful_aggregate():
    spec = spec_fixture()
    cfg, calls, _ = settings(spec)
    cfg.client_factory = endpoint_settings(spec, fail="all")[0].client_factory
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "failed"
    assert events(result, "decision")[0]["data"]["outcome"] == "error"
    assert not calls and not events(result, "output")


@pytest.mark.asyncio
async def test_repeated_runs_have_fresh_aggregate_state():
    spec = spec_fixture(count=1)
    cfg, calls, clients = settings(spec)
    for _ in range(2):
        run = await materialize(spec, settings=cfg)
        assert run.bindings["summarize"].delegate.llm_agg_impl.state.get_dataframe().empty
        result = await run.execute()
        assert result["status"] == "completed" and len(events(result, "output")) == 1
        assert run.bindings["summarize"].seen == [run.rows[0]["input_id"]]
    assert len(calls) == len(clients) == 2
    assert all(c._http_client.is_closed for c in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize("dtype,value", [("int", True), ("float", True), ("float", float("nan"))])
async def test_aggregate_rejects_wrong_numeric_types_and_nonfinite_values(dtype, value):
    spec = spec_fixture(count=1)
    spec["steps"][-1]["params"]["output_fields"] = {"metric": dtype}
    cfg, _, _ = settings(spec, output={"metric": value})
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "failed" and not events(result, "output")


@pytest.mark.parametrize("change", ["jev", "no_bound", "missing", "duplicate", "no_window", "row_consumer", "nested"])
def test_invalid_aggregate_contracts_fail_before_allocation(change):
    spec = spec_fixture()
    params = spec["steps"][-1]["params"]
    if change == "jev": spec["models"]["writer"] = {"backend": "jev", "model": "kev", "checkpoint": "pin"}
    elif change == "no_bound": spec["steps"][0]["params"].pop("max_window_size")
    elif change == "missing": params["input_fields"] = ["future"]
    elif change == "duplicate": params["input_fields"] = ["text", "text"]
    elif change == "no_window": spec["steps"].pop(0)
    elif change == "row_consumer": spec["steps"].append(map_step())
    elif change == "nested": params["output_fields"] = {"summary": "array"}
    with pytest.raises(ValidationError):
        executable_plan(spec)


@pytest.mark.asyncio
async def test_aggregate_api_preset_validation_snapshots_sse_and_error_counts():
    spec = spec_fixture()
    cfg, _, _ = settings(spec)
    async with client(cfg) as (http, manager):
        presets = (await http.get("/api/examples")).json()
        assert any(e["id"] == "mide_aggregate" for e in presets)
        receipt = await validate(http, spec)
        assert receipt["can_run"]
        assert receipt["plan"]["steps"][-1]["binding"] == {
            "node_id": "stories", "role": "window_function", "implementation": "LLMAggWindowFunction", "adapter": "TracedWindowAggregate"}
        changed = deepcopy(spec)
        changed["steps"][-1]["params"]["instruction"] = "Different summary instruction"
        response = await http.post("/api/runs", json={"validation_id": receipt["validation_id"], "spec": changed})
        assert response.status_code == 409
        created = await start(http, spec, receipt)
        await manager.runs[created["run_id"]].task
        snapshot = (await http.get(f"/api/runs/{created['run_id']}")).json()
        assert snapshot["status"] == "completed" and snapshot["counts"]["windows"] == 3
        assert snapshot["steps"]["summarize"]["event_types"]["aggregate_result"] == 3
        assert snapshot["steps"]["stories"]["event_types"]["window_closed"] == 3
        streamed = await http.get(f"/api/runs/{created['run_id']}/events?after=4")
        assert [json.loads(line[6:]) for line in streamed.text.splitlines() if line.startswith("data: ")] == snapshot["events"][4:]
    cfg, _, _ = settings(spec, fail=True)
    async with client(cfg) as (http, manager):
        created = await start(http, spec)
        await manager.runs[created["run_id"]].task
        snapshot = manager.runs[created["run_id"]].snapshot()
        assert snapshot["status"] == "failed" and snapshot["counts"]["inference_errors"] == 1
