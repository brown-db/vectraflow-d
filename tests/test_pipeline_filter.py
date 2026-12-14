"""Third operator: maintained membership, strict types, trace and lifecycle fidelity."""

import asyncio
from copy import deepcopy

import pytest
from pydantic import ValidationError

from vectraflow.op.cts_filter.jev import CtsJevFilterOp
from vectraflow.pipeline.runtime import ROW_SCHEMA, materialize
from vectraflow.pipeline.spec import executable_plan
from tests.test_pipeline_contract import example, endpoint_settings, events


@pytest.mark.asyncio
@pytest.mark.parametrize("threshold,indices", [(0.0, [0, 1, 2, 3, 4, 5]), (.7, [1, 3, 4]), (1.0, [])])
async def test_filter_threshold_drives_actual_graph_membership(threshold, indices):
    spec = example("w2e_filter")
    spec["steps"][0]["params"]["threshold"] = threshold
    cfg, calls = endpoint_settings(spec)
    run = await materialize(spec, settings=cfg)
    operator = run.bindings["cuba_filter"]
    assert isinstance(operator, CtsJevFilterOp)
    assert operator.get_output_schema() == ROW_SCHEMA
    assert operator.threshold == threshold
    assert len(run.graph.nodes) == 3
    result = await run.execute()
    assert result["status"] == "completed"
    expected = [run.rows[i]["input_id"] for i in indices]
    outputs = events(result, "output")
    assert [e["lineage"]["input_ids"][0] for e in outputs] == expected
    assert all(e["step_id"] == "results" and e["data"]["producer_step_id"] == "cuba_filter" for e in outputs)
    assert all(e["data"]["kind"] == "article" and "_arrival_monotonic_s" not in e["data"]["value"] for e in outputs)
    assert all(e["data"]["value"]["text"] == run.rows[i]["text"] for e, i in zip(outputs, indices))
    membership = events(result, "filter_result")
    assert len(membership) == len(events(result, "operator_input")) == len(events(result, "decision")) == 6
    assert all(e["step_id"] == "cuba_filter" for kind in ("filter_result", "operator_input", "decision") for e in events(result, kind))
    assert [e["data"]["emitted"] for e in membership] == [i in indices for i in range(6)]
    assert all(e["timing"]["arrival_to_emission_s"] >= e["timing"]["processing_s"] >= 0 for e in membership)
    assert membership[0]["data"]["before_source_eof"]
    assert len(calls) == 6 and all(q == spec["steps"][0]["params"]["question"] for q, _ in calls)
    assert not events(result, "ranking_update") and not events(result, "window")
    assert events(result, "run_started")[0]["data"]["synthetic_decisions"]


@pytest.mark.asyncio
async def test_filter_errors_are_not_rejections_or_outputs():
    spec = example("w2e_filter")
    cfg, _ = endpoint_settings(spec, fail="all")
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result["status"] == "failed"
    assert events(result, "decision")[0]["data"]["outcome"] == "error"
    assert events(result, "operator_error")
    assert all(e["data"]["outcome"] == "error" and e["data"]["emitted"] is None for e in events(result, "filter_result"))
    assert not events(result, "output")


@pytest.mark.asyncio
async def test_filter_cancellation_cleans_and_preserves_prefix():
    spec = example("w2e_filter")
    spec["source"]["arrival_rate"] = 1.0
    cfg, _ = endpoint_settings(spec)
    observed = asyncio.Event()
    run = await materialize(spec, settings=cfg, on_event=lambda e: observed.set() if e["type"] == "filter_result" else None)
    task = asyncio.create_task(run.execute())
    await asyncio.wait_for(observed.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert run.trace.events[-1]["type"] == "cancelled"
    assert events({"events": run.trace.events}, "filter_result")
    assert all(op._task is None or op._task.done() for op in run.nodes.values())
    assert all(client._http_client.is_closed for client in run.clients.values())


def test_filter_plan_types_and_registration_fidelity():
    spec = example("w2e_filter")
    plan = executable_plan(spec)
    step = plan["steps"][0]
    assert step["input_type"] == step["output_type"] == "article.v1"
    assert step["binding"] == {"node_id": "cuba_filter", "role": "filter", "implementation": "CtsJevFilterOp", "adapter": "TracedFilter"}
    changed = deepcopy(spec)
    changed["steps"][0]["params"]["threshold"] = .8
    assert executable_plan(changed)["spec_sha256"] != plan["spec_sha256"]


@pytest.mark.parametrize("change", ["threshold", "extra", "blank", "type", "composition"])
def test_filter_invalid_parameters_types_and_compositions_fail_validation(change):
    spec = example("w2e_filter")
    if change == "threshold": spec["steps"][0]["params"]["threshold"] = 1.1
    elif change == "extra": spec["steps"][0]["params"]["question_type"] = "choice"
    elif change == "blank": spec["steps"][0]["params"]["question"] = "  "
    elif change == "type": spec["steps"].append(example("mide_windows")["steps"][1])
    elif change == "composition": spec["steps"] = [example()["steps"][0], spec["steps"][0]]
    with pytest.raises(ValidationError, match="requires window.v1" if change == "type" else "upstream produces ranking_progress.v1" if change == "composition" else None):
        executable_plan(spec)
