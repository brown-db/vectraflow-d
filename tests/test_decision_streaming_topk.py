"""Constrained sem_window -> sem_topk query integration, without model downloads."""

import asyncio
import io
import json

import httpx
import pytest

from tests.helpers import replay as demo


def rows(count=6):
    return [{"input_id": str(i), "index": i, "text": f"text {i}"} for i in range(count)]


def endpoint_client(monkeypatch, endpoint):
    factory = demo.create_jev_client

    def create(*args, **kwargs):
        client = factory(*args, **kwargs)
        client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
        return client

    monkeypatch.setattr("vectraflow.model.jev.create_jev_client", create)
    monkeypatch.setattr(demo, "create_jev_client", create)
    monkeypatch.setattr("vectraflow.op.cts_filter.jev_scoring.create_jev_client",
                        demo.create_jev_client)


@pytest.mark.asyncio
async def test_topk_is_per_window_live_scored_and_accounted(monkeypatch):
    scores = [0.2, 0.9, 0.6, 0.8, 0.1, 0.4, 0.7]
    scored = []

    async def endpoint(request):
        body = json.loads(request.content)
        instruction = body["questions"]["q"]["instructions"]
        if instruction == "Important?":
            assert body["state"].startswith("text ")
            index = int(body["state"].split()[1])
            scored.append(index)
            probability = scores[index]
            await asyncio.sleep(0.001)
        else:
            probability = 0.9
        return httpx.Response(200, json={"model": "fixture", "answers": {"q": {"noul": probability}}})

    endpoint_client(monkeypatch, endpoint)
    writer, readable = io.StringIO(), io.StringIO()
    result = await demo.replay(rows(7), url="http://fixture", model="fixture", writer=writer,
                               arrival_rate=8, topk=2, importance_question="Important?",
                               max_window_size=3, readable_writer=readable)
    events = [json.loads(line) for line in writer.getvalue().splitlines()]
    windows = events[:-1]
    assert [[item["input_id"] for item in event["selected"]] for event in windows] == [
        ["1", "2"], ["3", "5"], ["6"]
    ]
    assert [[item["probability"] for item in event["selected"]] for event in windows] == [
        [0.9, 0.6], [0.8, 0.4], [0.7]
    ]
    assert windows[0]["before_source_eof"]
    assert windows[-1]["reason"] == "eof"
    assert [key for event in windows for key in event["input_ids"]] == [str(i) for i in range(7)]
    assert scored == list(range(7))
    assert result["topk_requests"] == 7 and result["topk_errors"] == 0
    assert result["selected_posts"] == 5
    assert 0 < result["topk_request_time_s"] <= result["topk_processing_time_s"]
    assert result["processing_time_s"] >= result["topk_processing_time_s"]
    assert all(event["topk_processing_s"] > 0 for event in windows)
    text = readable.getvalue()
    assert text.count("Window ") == 3 and "P(yes)=0.900" in text and "text 1" in text


@pytest.mark.asyncio
async def test_padding_is_not_published_and_zero_is_a_valid_score(monkeypatch):
    endpoint_client(monkeypatch, lambda request: httpx.Response(
        200, json={"answers": {"q": {"noul": 0.0}}}
    ))
    writer = io.StringIO()
    await demo.replay(rows(1), url="http://fixture", model="fixture", writer=writer,
                      arrival_rate=1000, topk=10)
    event = json.loads(writer.getvalue().splitlines()[0])
    assert len(event["selected"]) == 1
    assert event["selected"][0]["input_id"] == "0"
    assert event["selected"][0]["probability"] == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["http", "probability"])
async def test_failed_ranking_is_not_published_as_zero_scores(monkeypatch, invalid):
    def endpoint(request):
        if invalid == "http":
            return httpx.Response(503)
        return httpx.Response(200, json={"answers": {"q": {"noul": 1.5}}})

    endpoint_client(monkeypatch, endpoint)
    writer = io.StringIO()
    with pytest.raises(RuntimeError, match="WindowedOp failed"):
        await demo.replay(rows(1), url="http://fixture", model="fixture", writer=writer,
                          arrival_rate=1000, topk=2)
    events = [json.loads(line) for line in writer.getvalue().splitlines()]
    assert [event["type"] for event in events] == ["error"]
    assert events[0]["topk_errors"] == 1


@pytest.mark.asyncio
async def test_upstream_scoring_fallback_is_detected(monkeypatch):
    from vectraflow.op.jev_topk import JevTopKOp

    async def broken(*args):
        raise RuntimeError("unexpected scorer failure")

    monkeypatch.setattr(JevTopKOp, "score_tuples", broken)
    writer = io.StringIO()
    with pytest.raises(RuntimeError, match="WindowedOp failed"):
        await demo.replay(rows(1), url="http://fixture", model="fixture", writer=writer,
                          arrival_rate=1000, topk=1)
    assert json.loads(writer.getvalue())["topk_requests"] == 0


@pytest.mark.asyncio
async def test_configured_cli_outputs_provenance_posts_and_events(monkeypatch, tmp_path):
    data = tmp_path / "posts.tsv"
    data.write_text("tweet_id\ttext\ttopic\n1\tone\tsecret\n2\ttwo\tsecret\n3\tthree\tsecret\n")
    config = tmp_path / "query.json"
    config.write_text(json.dumps({
        "data": str(data), "offset": 0, "count": 3, "arrival_rate": 1000,
        "jev_url": "http://fixture", "jev_model": "fixture", "expected_run": "pinned",
        "topk": 1, "instruction": "Same?", "importance_question": "Important?",
        "max_window_size": 2,
    }))

    def endpoint(request):
        if request.method == "GET":
            return httpx.Response(200, json={"models": [{"name": "fixture", "run": "pinned"}]})
        body = json.loads(request.content)
        if body["questions"]["q"]["instructions"] == "Important?":
            assert body["state"] in {"one", "two", "three"}
            probability = 0.9 if body["state"] == "two" else 0.1
        else:
            assert body["questions"]["q"]["instructions"] == "Same?"
            probability = 0.9
        return httpx.Response(200, json={"answers": {"q": {"noul": probability}}})

    endpoint_client(monkeypatch, endpoint)
    output, readable = tmp_path / "events.ndjson", tmp_path / "selected.txt"
    args = demo.parse_args(["--config", str(config), "--output", str(output),
                            "--readable-output", str(readable), "--topk", "2"])
    await demo.main(args)
    events = [json.loads(line) for line in output.read_text().splitlines()]
    assert events[0]["type"] == "run" and events[-1]["type"] == "complete"
    assert events[0]["config"]["topk"] == 2  # CLI overrides JSON.
    assert events[0]["served_model"]["run"] == "pinned"
    assert len(events[0]["input_sha256"]) == 64
    assert events[1]["selected"][0]["text"] == "two"
    assert events[-1]["topk_requests"] == 3
    assert "sem_window → sem_topk(2)" in readable.read_text()


@pytest.mark.parametrize("config", [{"planner": "anything"}, {"topk": True},
                                    {"topk": 0}, {"importance_question": ""}])
def test_invalid_config_rejected_before_inference(tmp_path, config):
    path = tmp_path / "query.json"
    path.write_text(json.dumps({"jev_url": "http://fixture", **config}))
    with pytest.raises(SystemExit):
        demo.parse_args(["--config", str(path)])
