"""Thin publication adapter over maintained persistent CTS top-k and graph.

Loaded only for live/fake execution. Recorded replay needs no ML imports.
"""

import asyncio
from copy import deepcopy
import hashlib
import json
import inspect
import time
from pathlib import Path

import httpx

from vectraflow.core.execution_graph import ExecutionGraph
from vectraflow.model.jev import create_jev_client
from vectraflow.op import Op
from vectraflow.op.cts_topk import CtsJevTopKOp
from vectraflow.op.source import SourceOp

from .engine import RunFailure

SCHEMA = {"id": "str", "text": "str", "published_at": "str"}


def make_client(settings, mode):
    if settings.client_factory:
        return settings.client_factory()
    if mode == "live":
        return create_jev_client(settings.jev_model, settings.jev_url,
                                 settings.request_timeout_s, api_key=settings.jev_api_key)
    client = create_jev_client("development-fake", "http://development.invalid")
    # Replace the unopened default HTTP client in execute_live (close it first).
    return client


async def prepare_client(settings, mode):
    client = make_client(settings, mode)
    if inspect.isawaitable(client):
        client = await client
    if mode == "fake" and not settings.client_factory:
        await client._http_client.aclose()

        def fake(request):
            payload = json.loads(request.content)
            token = payload["state"] + payload["questions"]["q"]["instructions"]
            score = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % 950 / 1000
            return httpx.Response(200, json={"model": "development-fake",
                                           "answers": {"q": {"noul": score}}})

        client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    return client


async def model_provenance(client, settings, mode):
    if mode == "fake":
        return {"execution": "fake", "model": "development-fake",
                "synthetic_decisions": True, "checkpoint": None}
    try:
        response = await client._http_client.get(f"{client.base_url}/v1/models")
        response.raise_for_status()
        body = response.json()
        entries = body.get("models", body.get("data", []))
        matches = [x for x in entries if x.get("name", x.get("id")) == settings.jev_model]
        if len(matches) != 1 or matches[0].get("truncate_states"):
            raise RunFailure("model_verification_failed")
        card = matches[0]
        if settings.expected_checkpoint and card.get("run") != settings.expected_checkpoint:
            raise RunFailure("checkpoint_mismatch")
        # Deliberately do not pass arbitrary provider metadata/URLs to clients.
        return {"execution": "live", "model": settings.jev_model,
                "checkpoint": card.get("run"), "base_model": card.get("base"),
                "checkpoint_verified": bool(settings.expected_checkpoint),
                "model_identity_verified": True,
                "verification": "checkpoint" if settings.expected_checkpoint else "model_identity"}
    except RunFailure:
        raise
    except Exception:
        raise RunFailure("model_verification_failed") from None


class Arrivals(SourceOp):
    def __init__(self, run, articles):
        super().__init__(data=articles, schema=dict(SCHEMA), arrival_lambda=run.request.replay_speed,
                         arrival_seed=42, stamp_arrival=True)
        self.owner = run

    async def _emit_record(self, row):
        await super()._emit_record(row)
        self.owner.publish("article", {
            "article": {k: row[k] for k in SCHEMA},
            "arrival_elapsed_s": row["_arrival_monotonic_s"] - self.owner.started})


class ObservedClient:
    """Observe actual JevDecision objects; scoring remains in Shu's operator."""

    def __init__(self, delegate, callback):
        self.delegate, self.callback = delegate, callback

    async def decide_batch(self, states, instructions, **kwargs):
        try:
            decisions = await self.delegate.decide_batch(states, instructions, **kwargs)
        except asyncio.CancelledError:
            self.callback(instructions, None, "cancelled")
            raise
        except Exception:
            self.callback(instructions, None, "error")
            # Static exception: upstream diagnostics must not print private URLs.
            raise RunFailure("inference_failed") from None
        self.callback(instructions, decisions, None)
        return decisions

    async def close(self):
        await self.delegate.close()


class PublishTopK(Op):
    def __init__(self, run, source, selector):
        super().__init__(enable_metrics=False)
        self.owner, self.source, self.selector = run, source, selector
        self.error = None
        self.seen = []
        self.current = None
        self.batch_started = None
        self.observed = set()

    def get_output_schema(self):
        return {}

    def _get_batching_size(self):
        return 1

    def observe(self, instructions, decisions, interrupted):
        question = next(q for q in self.owner.request.questions if q.question == instructions)
        self.observed.add(question.id)
        decision = decisions[0] if decisions and len(decisions) == 1 else None
        error = interrupted or ("error" if decision is None or decision.error else None)
        now = time.monotonic()
        self.owner.publish("decision", {
            "article_id": self.current["id"], "query_id": question.id,
            "outcome": error or ("eligible" if decision.probability >= self.owner.request.eligibility_threshold else "ineligible"),
            "score": None if error else decision.probability,
            "error_code": "inference_failed" if error == "error" else None,
            "request_s": decision.latency_s if decision else None,
            "processing_s": now - self.batch_started,
            "arrival_to_emission_s": now - self.current["_arrival_monotonic_s"],
            "timing_scope": "article dispatch to this query outcome",
        })

    async def process(self, tuples):
        try:
            for row in tuples:
                self.current, self.observed = row, set()
                self.batch_started = time.monotonic()
                before = self.selector.jev_metrics.total_requests
                await self.selector.process([row])
                expected = len(self.owner.request.questions)
                if len(self.observed) != expected:
                    raise RunFailure("incomplete_inference")
                if self.owner.state["counts"]["inference_errors"]:
                    raise RunFailure("inference_failed")
                if self.selector.jev_metrics.total_requests - before != expected:
                    raise RunFailure("incomplete_inference")
                for query_id, entries in self.selector.ranked_groups().items():
                    items = [{"article_id": article["id"], "score": score, "rank": i + 1}
                             for i, (score, _, article) in enumerate(entries)
                             if score >= self.owner.request.eligibility_threshold]
                    old = self.owner.state["watchlists"][query_id]
                    if items != old["items"]:
                        now = time.monotonic()
                        self.owner.publish("ranking_update", {
                            "query_id": query_id, "revision": old["revision"] + 1, "items": items,
                            "trigger_article_id": row["id"],
                            "before_source_eof": not self.source.finished,
                            "processing_s": now - self.batch_started,
                            "arrival_to_emission_s": now - row["_arrival_monotonic_s"],
                        })
                self.seen.append(row["id"])
            # Snapshot actual published heap state at processing time. Downstream
            # consumers receive typed live results even when rankings do not change.
            rankings = deepcopy(self.owner.state["watchlists"])
            input_ids = list(dict.fromkeys([self.current["id"], *[
                item["article_id"] for ranking in rankings.values() for item in ranking["items"]]]))
            return [{"processed": len(self.seen), "rankings": rankings, "input_ids": input_ids,
                     "trigger_article_id": self.current["id"],
                     "arrival_to_emission_s": time.monotonic() - self.current["_arrival_monotonic_s"]}]
        except Exception as exc:
            self.error = exc
            raise

    async def cleanup(self):
        await self.selector.cleanup()


async def execute_live(run, settings, articles):
    client = await prepare_client(settings, run.request.mode)
    graph = None
    try:
        provenance = await model_provenance(client, settings, run.request.mode)
        provenance.update(input_sha256=hashlib.sha256(json.dumps(articles, sort_keys=True).encode()).hexdigest(),
                          ordering="stable publication-date order, original W2E row IDs",
                          score_meaning="model answer score; not calibrated confidence",
                          runtime_revision=settings.provider_revision,
                          operator_source_sha256=hashlib.sha256(b"".join(
                              (Path(__file__).parents[1] / path).read_bytes()
                              for path in ("op/cts_topk/jev.py", "op/cts_topk/heaps.py",
                                           "op/cts_filter/jev_scoring.py"))).hexdigest())
        run.publish("run_started", {"provenance": provenance})
        source = Arrivals(run, articles)
        selector = CtsJevTopKOp(
            k=run.request.k, input_schema=dict(SCHEMA),
            values=[q.id for q in run.request.questions],
            scoring_instruction_template=[q.question for q in run.request.questions],
            text_fields=["text"], include_field_names=False, prompt_batch_size=1,
            model_name=settings.jev_model, base_url=settings.jev_url or "http://development.invalid",
            request_timeout_s=settings.request_timeout_s,
        )
        await selector.jev_client.close()
        publisher = PublishTopK(run, source, selector)
        selector.jev_client = ObservedClient(client, publisher.observe)
        graph = ExecutionGraph()
        graph.add_node(source)
        graph.add_edge(source, publisher)
        await graph.execute()
        if source.error or publisher.error:
            raise RunFailure("inference_failed" if run.state["counts"]["inference_errors"] else "execution_failed")
        if publisher.seen != [a["id"] for a in articles]:
            raise RunFailure("input_accounting_failed")
    finally:
        try:
            if graph:
                # Graph cancels its monitors; also own/drain operator tasks.
                tasks = [op._task for op in graph.nodes if getattr(op, "_task", None)]
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await graph.cleanup()
        finally:
            await client.close()
