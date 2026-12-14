"""Plan fidelity through real graphs; only the HTTP inference endpoint is fake."""

import asyncio
from copy import deepcopy
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from vectraflow.pipeline.spec import PipelineSpec, executable_plan
from vectraflow.pipeline.runtime import materialize, load_source
from vectraflow.watchlist.engine import Settings, reduce_event
from vectraflow.model.jev import create_jev_client

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/pipelines"


def example(name="w2e_watchlist"):
    spec = json.loads((EXAMPLES / f"{name}.json").read_text())
    spec["source"].update(count=6, arrival_rate=100.0)
    return spec


def endpoint_settings(spec, *, scores=None, continuity=.9, fail=None, pin="pinned"):
    rows = load_source(PipelineSpec.model_validate(spec).source)
    scores = scores or [.1, .7, .3, .9, .8, .4]
    by_text = {r["text"].strip(): score for r, score in zip(rows, scores)}
    calls = []

    async def factory():
        client = create_jev_client("development-fake", "http://fixture")
        await client._http_client.aclose()

        async def endpoint(request):
            if request.method == "GET":
                return httpx.Response(200, json={"models": [{"name": "development-fake", "run": pin}]})
            body = json.loads(request.content)
            question = body["questions"]["q"]["instructions"]
            state = body["state"]
            calls.append((question, state))
            if fail == "all" or question == fail:
                return httpx.Response(503)
            probability = continuity if state.startswith("Previous:\n") else by_text[state]
            await asyncio.sleep(.001)
            return httpx.Response(200, json={"model": "development-fake", "answers": {"q": {"noul": probability}}})

        client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
        return client

    return Settings(client_factory=factory, max_run_s=10, jev_url="http://fixture"), calls


def events(result, kind):
    return [e for e in result["events"] if e["type"] == kind]


@pytest.mark.asyncio
async def test_watchlist_plan_is_real_and_replacements_are_incremental():
    spec = example()
    spec["steps"][0]["params"].update(k=1, eligibility_threshold=.5)
    cfg, calls = endpoint_settings(spec)
    observed = []
    run = await materialize(spec, settings=cfg, on_event=observed.append)
    assert type(run.graph).__name__ == "ExecutionGraph"
    assert type(run.bindings["cuba_watch"]).__name__ == "CtsJevTopKOp"
    assert run.bindings["cuba_watch"].k == 1
    assert [[a, b] for a, b in run.plan["runtime_edges"]] == [["news", "cuba_watch"], ["cuba_watch", "results"]]
    assert len(run.graph.nodes) == 3
    result = await run.execute()
    assert result["status"] == "completed"
    changes = events(result, "ranking_update")
    assert [e["data"]["trigger_article_id"] for e in changes] == [run.rows[1]["id"], run.rows[3]["id"]]
    assert changes[0]["data"]["before_source_eof"] is True
    assert all(e["step_id"] == "cuba_watch" for e in changes)
    assert len(calls) == 6 and len(events(result, "decision")) == 6
    assert len(events(result, "article")) == 6
    assert observed == result["events"]
    assert result["events"][0]["type"] == "run_created"
    assert [e["seq"] for e in observed] == list(range(1, len(observed) + 1))
    assert all(e["data"]["arrival_to_emission_s"] >= e["data"]["processing_s"] for e in changes)
    assert "http://fixture" not in json.dumps(result)
    # Every native event is intact and sufficient for the existing watchlist reducer.
    native = [e["native_event"] for e in observed if "native_event" in e]
    state = deepcopy(result["watchlist"])
    state.update(seq=0, status="created", articles={}, provenance=None, terminal=None)
    state["counts"] = {key: 0 for key in state["counts"]}
    state["watchlists"] = {"cuba-us": {"revision": 0, "items": []}}
    for event in native:
        reduce_event(state, event)
    assert state == result["watchlist"]
    assert native[-1]["type"] == "completed"
    assert run.runtime_bindings()[1]["graph_operator_id"] is not None
    with pytest.raises(ValueError, match="single-use"):
        await run.execute()


@pytest.mark.asyncio
async def test_editing_watchlist_k_question_and_cutoff_changes_plan_and_execution():
    one = example()
    one["steps"][0]["params"].update(k=1, eligibility_threshold=.5)
    two = deepcopy(one)
    two["steps"][0]["params"].update(k=2, eligibility_threshold=.75)
    two["steps"][0]["params"]["questions"][0]["question"] = "Edited question?"
    cfg, calls = endpoint_settings(one)
    first = await (await materialize(one, settings=cfg)).execute()
    cfg2, calls2 = endpoint_settings(two)
    second = await (await materialize(two, settings=cfg2)).execute()
    assert executable_plan(one)["spec_sha256"] != executable_plan(two)["spec_sha256"]
    assert len(first["watchlist"]["watchlists"]["cuba-us"]["items"]) == 1
    assert len(second["watchlist"]["watchlists"]["cuba-us"]["items"]) == 2
    assert all(question == "Edited question?" for question, _ in calls2)
    assert len(events(second, "ranking_update")) == 2
    assert calls[0][0] != calls2[0][0]


@pytest.mark.asyncio
async def test_window_steps_bind_to_one_windowed_operator_and_reset_per_window():
    spec = example("mide_windows")
    spec["steps"][0]["params"]["max_window_size"] = 3
    spec["steps"][1]["params"]["k"] = 1
    cfg, calls = endpoint_settings(spec)
    run = await materialize(spec, settings=cfg)
    assert type(run.nodes["stories"]).__name__ == "WindowedOp"
    assert run.nodes["stories"].window_assigner is run.bindings["stories"]
    assert run.nodes["stories"].window_function is run.bindings["important"]
    result = await run.execute()
    assert result["status"] == "completed"
    windows = events(result, "window")
    assert [e["data"]["count"] for e in windows] == [3, 3]
    assert [[r["input_id"] for r in e["data"]["selected"]] for e in windows] == [[run.rows[1]["id"]], [run.rows[3]["id"]]]
    assert windows[0]["data"]["before_source_eof"]
    assert windows[-1]["data"]["reason"] == "eof"
    assert [e["step_id"] for e in windows] == ["important", "important"]
    assert {e["step_id"] for e in events(result, "window_closed")} == {"stories"}
    assert {e["step_id"] for e in events(result, "decision")} == {"stories", "important"}
    assert {e["step_id"] for e in events(result, "output")} == {"results"}
    assert [i for e in windows for i in e["data"]["input_ids"]] == [r["id"] for r in run.rows]
    assert len(calls) == 10  # four continuity + six selection requests; capacity skips comparison.
    assert len(windows[0]["data"]["arrival_to_emission_s"]) == 3


@pytest.mark.asyncio
async def test_window_threshold_changes_real_boundaries_and_k_changes_selection():
    low = example("mide_windows")
    low["steps"][0]["params"].update(threshold=.5, max_window_size=None)
    high = deepcopy(low)
    high["steps"][0]["params"]["threshold"] = .95
    cfg, _ = endpoint_settings(low)
    cfg2, _ = endpoint_settings(high)
    a = await (await materialize(low, settings=cfg)).execute()
    b = await (await materialize(high, settings=cfg2)).execute()
    assert [e["data"]["count"] for e in events(a, "window")] == [6]
    assert [e["data"]["count"] for e in events(b, "window")] == [1] * 6
    assert len(events(a, "window")[0]["data"]["selected"]) == 2
    changed = deepcopy(low)
    changed["steps"][1]["params"]["k"] = 1
    cfg3, _ = endpoint_settings(changed)
    c = await (await materialize(changed, settings=cfg3)).execute()
    assert len(events(c, "window")[0]["data"]["selected"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["watch", "continuity", "selection"])
async def test_inference_failures_are_visible_and_never_successful_rankings(path):
    spec = example() if path == "watch" else example("mide_windows")
    fail = "all" if path == "watch" else spec["steps"][0 if path == "continuity" else 1]["params"]["instruction" if path == "continuity" else "question"]
    cfg, _ = endpoint_settings(spec, fail=fail)
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "failed"
    assert any(e["data"]["outcome"] == "error" for e in events(result, "decision"))
    assert not events(result, "ranking_update")
    assert not events(result, "window")
    assert events(result, "operator_error")


@pytest.mark.asyncio
async def test_checkpoint_mismatch_fails_before_source_or_inference():
    spec = example()
    spec["models"]["decision"] = {"backend": "jev", "model": "development-fake", "checkpoint": "expected"}
    cfg, calls = endpoint_settings(spec, pin="different")
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "failed"
    assert result["events"][-1]["data"]["code"] == "checkpoint_mismatch"
    assert not calls and not events(result, "article")


@pytest.mark.asyncio
async def test_cancellation_cleans_graph_and_retains_prefix():
    spec = example()
    spec["source"]["arrival_rate"] = 1.0
    cfg, _ = endpoint_settings(spec)
    first = asyncio.Event()
    run = await materialize(spec, settings=cfg, on_event=lambda e: first.set() if e["type"] == "decision" else None)
    task = asyncio.create_task(run.execute())
    await asyncio.wait_for(first.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert run.trace.events[-1]["type"] == "cancelled"
    assert any(e["type"] == "decision" for e in run.trace.events)
    assert all(op._task is None or op._task.done() for op in run.nodes.values())
    assert all(client._http_client.is_closed for client in run.clients.values())


@pytest.mark.parametrize("change", ["unknown_op", "unknown_parameter", "unknown_backend", "reverse_order", "duplicate_id", "unused_model", "missing_model", "eof", "bool_k", "bad_version", "extra_step", "endpoint", "nan", "fake_model", "unpinned"])
def test_invalid_specs_are_explicitly_rejected(change):
    spec = example("mide_windows") if change == "reverse_order" else example()
    if change == "unknown_op": spec["steps"][0]["op"] = "map"
    elif change == "unknown_parameter": spec["steps"][0]["params"]["reverse"] = False
    elif change == "unknown_backend": spec["models"]["decision"]["backend"] = "openai"
    elif change == "reverse_order": spec["steps"].reverse()
    elif change == "duplicate_id": spec["output"]["id"] = spec["source"]["id"]
    elif change == "unused_model": spec["models"]["unused"] = deepcopy(spec["models"]["decision"])
    elif change == "missing_model": spec["steps"][0]["model"] = "absent"
    elif change == "eof": spec["steps"][0]["params"]["publication"] = "eof"
    elif change == "bool_k": spec["steps"][0]["params"]["k"] = True
    elif change == "bad_version": spec["schema_version"] = "pipeline.v999"
    elif change == "extra_step": spec["steps"].append(deepcopy(spec["steps"][0]))
    elif change == "endpoint": spec["models"]["decision"]["base_url"] = "http://private"
    elif change == "nan": spec["source"]["arrival_rate"] = float("nan")
    elif change == "fake_model": spec["models"]["decision"]["model"] = "real-model"
    elif change == "unpinned": spec["models"]["decision"] = {"backend": "jev", "model": "real-model"}
    with pytest.raises(ValidationError):
        executable_plan(spec)


@pytest.mark.asyncio
async def test_invalid_source_and_missing_live_endpoint_allocate_no_clients():
    spec = example()
    spec["source"]["offset"] = 1000000
    with pytest.raises(ValueError, match="source slice"):
        await materialize(spec)
    spec = example()
    spec["models"]["decision"] = {"backend": "jev", "model": "kev-latest", "checkpoint": "pinned"}
    with pytest.raises(ValueError, match="server-side"):
        await materialize(spec, settings=Settings())


@pytest.mark.asyncio
async def test_plan_is_defensive_and_model_backend_changes_provenance():
    spec = example()
    cfg, _ = endpoint_settings(spec)
    run = await materialize(spec, settings=cfg)
    expected = run.plan
    spec["steps"][0]["params"]["k"] = 10
    view = run.plan
    view["steps"].clear()
    assert run.plan == expected
    result = await run.execute()
    assert events(result, "run_started")[0]["data"]["synthetic_decisions"] is True
    live = deepcopy(expected["spec"])
    live["models"]["decision"] = {"backend": "jev", "model": "development-fake", "checkpoint": "pinned"}
    cfg2, _ = endpoint_settings(live)
    result2 = await (await materialize(live, settings=cfg2)).execute()
    assert result2["status"] == "completed"
    provenance = events(result2, "run_started")[0]["data"]
    assert provenance["models"]["decision"]["checkpoint_verified"] is True
    assert provenance["models"]["decision"]["checkpoint"] == "pinned"
    assert provenance["synthetic_decisions"] is False
