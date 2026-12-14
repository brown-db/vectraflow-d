"""Maintained MapOp/Generator/HTTP execution; deterministic provider fixtures only."""

import asyncio
from copy import deepcopy
import json

import httpx
from openai import AsyncOpenAI
import pytest
from pydantic import ValidationError

from vectraflow.op.map import MapOp
from vectraflow.pipeline.map_events import GenerativeClient
from vectraflow.pipeline.runtime import materialize
from vectraflow.pipeline.spec import executable_plan
from tests.test_pipeline_contract import example, endpoint_settings, events
from tests.test_studio_api import client, validate, start


def map_step(name="extract", inputs=None, outputs=None):
    return {"id": name, "op": "sem_map", "model": "writer", "params": {
        "instruction": "Extract the topic and whether this is news.",
        "input_fields": inputs or ["text"], "output_fields": outputs or {"topic": "str", "is_news": "bool"}}}


def spec_fixture():
    spec = example("w2e_filter")
    spec["source"]["arrival_rate"] = 10.0
    spec["models"]["writer"] = {"backend": "generative", "model": "fixture-writer", "checkpoint": "revision-1"}
    spec["steps"].append(map_step())
    return spec


def settings_fixture(spec, *, output=None, fail=False, identity="revision-1", block=None, model_entries=None):
    cfg, decisions = endpoint_settings(spec)
    calls, clients = [], []

    async def factory(profile):
        provider = GenerativeClient(profile.model, "http://generation.fixture/v1")
        await provider.close()

        async def endpoint(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": model_entries if model_entries is not None else
                                                [{"id": profile.model, "checkpoint": identity}]})
            body = json.loads(request.content)
            calls.append(body)
            if block:
                block.set()
                await asyncio.Event().wait()
            if fail:
                return httpx.Response(503)
            payload = output(body) if callable(output) else output if output is not None else [{"topic": "Cuba", "is_news": True}]
            return httpx.Response(200, json={"id": "fixture-completion", "object": "chat.completion",
                "created": 0, "model": profile.model, "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(payload)}}]})

        provider._http_client = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
        provider.client = AsyncOpenAI(base_url="http://generation.fixture/v1", api_key="fixture", max_retries=0,
                                      http_client=provider._http_client)
        clients.append(provider)
        return provider

    cfg.generative_url = "http://generation.fixture/v1"
    cfg.generative_client_factory = factory
    return cfg, calls, clients


@pytest.mark.asyncio
async def test_filter_map_graph_fields_lineage_and_state_reset():
    spec = spec_fixture()
    for _ in range(2):
        cfg, calls, clients = settings_fixture(spec)
        run = await materialize(spec, settings=cfg)
        assert isinstance(run.bindings["extract"], MapOp)
        assert len(run.graph.nodes) == 4
        assert run.plan["runtime_edges"] == [["news", "cuba_filter"], ["cuba_filter", "extract"], ["extract", "results"]]
        result = await run.execute()
        assert result["status"] == "completed"
        accepted = [r for r in run.rows if r["index"] in [1, 3, 4]]
        outputs = events(result, "output")
        assert len(outputs) == len(calls) == 3
        for event, row in zip(outputs, accepted):
            value = event["data"]["value"]
            assert value["topic"] == "Cuba" and value["is_news"] is True
            assert value["text"] == row["text"] and value["input_id"] == row["input_id"]
            assert event["lineage"] == {"input_ids": [row["input_id"]], "producer_step_id": "extract"}
            assert "_arrival_monotonic_s" not in value
        generated = events(result, "map_result")
        assert all(e["step_id"] == "extract" and e["data"]["outcome"] == "generated" for e in generated)
        assert generated[0]["data"]["before_source_eof"]
        assert all(e["timing"]["arrival_to_emission_s"] >= e["timing"]["processing_s"] >= 0 for e in generated)
        provenance = events(result, "run_started")[0]["data"]["models"]["writer"]
        assert provenance["checkpoint_verified"] and provenance["checkpoint"] == "revision-1"
        assert all(p._http_client.is_closed for p in clients)
        assert "generation.fixture" not in json.dumps(result)
        # Only the explicit input projection reaches the maintained prompt builder.
        prompts = "\n".join(m["content"] for call in calls for m in call["messages"])
        assert "text" in prompts and "Extract the topic" in prompts
        assert "published_at" not in prompts and "_arrival_monotonic_s" not in prompts


@pytest.mark.asyncio
async def test_map_map_filter_composes_and_uses_derived_fields():
    spec = spec_fixture()
    spec["steps"] = [map_step(), map_step("classify", ["topic"], {"category": "str"}), spec["steps"][0]]
    cfg, _, _ = settings_fixture(spec)
    # Different structured fixture output for each declared output schema.
    base_factory = cfg.generative_client_factory

    async def factory(profile):
        provider = await base_factory(profile)
        complete_batch = provider.complete_batch

        async def complete(system, user, output_schema=None, **kwargs):
            if output_schema == {"category": "str"}:
                assert "Cuba" in system[0]
                return [[json.dumps({"category": "politics"})]]
            return await complete_batch(system, user, output_schema, **kwargs)

        provider.complete_batch = complete
        return provider

    cfg.generative_client_factory = factory
    run = await materialize(spec, settings=cfg)
    assert run.bindings["cuba_filter"].get_output_schema()["category"] == "str"
    assert run.plan["steps"][1]["input_schema"]["topic"] == "str"
    result = await run.execute()
    assert result["status"] == "completed"
    assert len(events(result, "map_result")) == 12
    assert [e["data"]["value"]["category"] for e in events(result, "output")] == ["politics"] * 3


@pytest.mark.asyncio
async def test_standalone_map_preserves_numeric_and_boolean_output_types():
    spec = spec_fixture()
    spec["models"].pop("decision")
    spec["steps"] = [map_step(outputs={"items": "int", "impact": "float", "is_news": "bool"})]
    cfg, _, _ = settings_fixture(spec, output={"items": 2, "impact": .75, "is_news": False})
    run = await materialize(spec, settings=cfg)
    assert len(run.graph.nodes) == 3
    result = await run.execute()
    assert result["status"] == "completed"
    outputs = events(result, "output")
    assert len(outputs) == 6
    assert all(type(e["data"]["value"]["items"]) is int and
               type(e["data"]["value"]["impact"]) is float and
               e["data"]["value"]["is_news"] is False for e in outputs)
    assert not events(result, "decision")


@pytest.mark.asyncio
async def test_no_matching_inputs_means_no_generation_and_successful_empty_output():
    spec = spec_fixture()
    spec["steps"][0]["params"]["threshold"] = 1.0
    cfg, calls, _ = settings_fixture(spec)
    run = await materialize(spec, settings=cfg)
    result = await run.execute()
    assert result["status"] == "completed"
    assert not calls and not events(result, "map_result") and not events(result, "output")
    assert run.bindings["extract"].seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("dtype,value", [("int", True), ("float", True), ("float", float("nan"))])
async def test_numeric_outputs_reject_booleans_and_nonfinite_values(dtype, value):
    spec = spec_fixture()
    spec["steps"][-1] = map_step(outputs={"metric": dtype})
    cfg, _, _ = settings_fixture(spec, output={"metric": value})
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "failed" and not events(result, "output")


@pytest.mark.asyncio
@pytest.mark.parametrize("output", [[], [{"topic": "a", "is_news": True}] * 2,
    [{"topic": "a"}], [{"topic": 1, "is_news": True}], [{"topic": "a", "is_news": "true"}],
    [{"topic": "a", "is_news": True, "unexpected": 1}]])
async def test_invalid_generated_records_fail_without_output(output):
    spec = spec_fixture()
    cfg, _, _ = settings_fixture(spec, output=output)
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "failed"
    assert events(result, "map_result")[0]["data"]["outcome"] == "error"
    assert events(result, "operator_error")
    assert not events(result, "output")
    assert result["events"][-1]["data"]["inference_errors"] > 0


@pytest.mark.asyncio
async def test_provider_error_and_identity_failures_are_observable():
    spec = spec_fixture()
    cfg, _, _ = settings_fixture(spec, fail=True)
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "failed" and not events(result, "output")
    assert events(result, "map_result")[0]["data"]["outcome"] == "error"
    cfg, calls, _ = settings_fixture(spec, identity="wrong")
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "failed" and not calls and not events(result, "article")
    assert result["events"][-1]["data"]["code"] == "generative_identity_failed"


@pytest.mark.asyncio
async def test_duplicate_generative_alias_fails_before_arrivals():
    spec = spec_fixture()
    entry = {"id": "fixture-writer", "checkpoint": "revision-1"}
    cfg, calls, clients = settings_fixture(spec, model_entries=[entry, entry])
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "failed"
    assert result["events"][-1]["data"]["code"] == "generative_identity_failed"
    assert not calls and not events(result, "article") and not events(result, "run_started")
    assert all(provider._http_client.is_closed for provider in clients)


@pytest.mark.asyncio
async def test_cancel_during_generation_closes_clients_and_retains_trace():
    spec = spec_fixture()
    active = asyncio.Event()
    cfg, _, clients = settings_fixture(spec, block=active)
    run = await materialize(spec, settings=cfg)
    task = asyncio.create_task(run.execute())
    await asyncio.wait_for(active.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert run.trace.events[-1]["type"] == "cancelled"
    assert events({"events": run.trace.events}, "map_result")[-1]["data"]["outcome"] == "cancelled"
    assert all(p._http_client.is_closed for p in clients)
    assert all(op._task is None or op._task.done() for op in run.nodes.values())


@pytest.mark.parametrize("change", ["jev", "missing", "duplicate", "overwrite", "lineage", "future", "nested"])
def test_map_rejects_unsupported_capabilities_and_field_contracts(change):
    spec = spec_fixture()
    params = spec["steps"][-1]["params"]
    if change == "jev":
        spec["models"]["writer"] = {"backend": "jev", "model": "kev", "checkpoint": "pin"}
    elif change == "missing": params["input_fields"] = ["missing"]
    elif change == "duplicate": params["input_fields"] = ["text", "text"]
    elif change == "overwrite": params["output_fields"] = {"text": "str"}
    elif change == "lineage": params["output_fields"] = {"input_ids": "str"}
    elif change == "future": params["input_fields"] = ["topic"]
    elif change == "nested": params["output_fields"] = {"entities": "array"}
    with pytest.raises(ValidationError):
        executable_plan(spec)


@pytest.mark.asyncio
async def test_map_api_readiness_receipt_snapshot_and_trace():
    spec = spec_fixture()
    cfg, _, _ = settings_fixture(spec)
    async with client(cfg) as (http, manager):
        cfg.generative_url = None
        receipt = await validate(http, spec)
        assert receipt["can_run"] is False
        response = await http.post("/api/runs", json={"validation_id": receipt["validation_id"], "spec": spec})
        assert response.status_code == 422 and not manager.runs
        cfg.generative_url = "http://generation.fixture/v1"
        receipt = await validate(http, spec)
        assert receipt["can_run"] is True
        draft = deepcopy(spec)
        draft["steps"][-1]["params"]["output_fields"]["topic"] = "int"
        response = await http.post("/api/runs", json={"validation_id": receipt["validation_id"], "spec": draft})
        assert response.status_code == 409
        created = await start(http, spec, receipt)
        await manager.runs[created["run_id"]].task
        response = await http.get(f"/api/runs/{created['run_id']}")
        snapshot = response.json()
        assert snapshot["status"] == "completed"
        assert snapshot["steps"]["extract"]["event_types"]["map_result"] == 3
        assert snapshot["errors"] == []
        assert any(e["data"].get("kind") == "record" for e in snapshot["events"])
        response = await http.get(f"/api/runs/{created['run_id']}/events?after=4")
        streamed = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert streamed == snapshot["events"][4:]
