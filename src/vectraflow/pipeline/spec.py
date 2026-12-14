"""The executable subset, not a description of aspirational operators."""

import hashlib
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from vectraflow.watchlist.schema import Question
from .catalog import OPERATORS, operator_contract, runtime_groups as resolve_runtime_groups

ARTICLE_FIELDS = {"id": "str", "input_id": "str", "index": "int", "text": "str", "published_at": "str"}

Id = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Model(Strict):
    backend: Literal["jev", "fake", "generative", "embedding"]
    model: Text
    checkpoint: Text | None = None
    verification: Literal["checkpoint", "model_identity"] | None = Field(default=None,
        title="Decision model verification",
        description="Jev defaults to checkpoint verification. Explicit model_identity checks the served model ID only, for compatible servers such as llama.cpp; model weights are not verified. Endpoints and credentials stay server-side.")

    @model_validator(mode="after")
    def supported_model(self):
        if self.backend == "jev":
            if self.verification == "model_identity":
                if self.checkpoint is not None:
                    raise ValueError("model_identity does not verify a checkpoint; remove the pin or select checkpoint verification")
            elif not self.checkpoint:
                raise ValueError("jev requires an expected checkpoint unless model_identity verification is explicitly selected")
        elif self.verification is not None:
            raise ValueError("decision model verification applies only to the jev backend")
        if self.backend == "fake" and (self.model != "development-fake" or self.checkpoint is not None):
            raise ValueError("fake requires model development-fake and no checkpoint")
        return self


class ReplaySource(Strict):
    id: Id
    type: Literal["replay"]
    dataset: Literal["w2e_cuba", "mide"]
    offset: int = Field(default=0, ge=0)
    count: int = Field(ge=0, le=2000)
    arrival_rate: float = Field(ge=.1, le=1000)
    seed: int = Field(default=42, ge=0)


class FeedSource(Strict):
    id: Id
    type: Literal["rss"]
    url: str = Field(min_length=1, max_length=2000)
    poll_interval_s: float = Field(default=30.0, ge=.1, le=86400, title="Polling interval (seconds)")
    initial_max_records: int = Field(default=100, ge=0, le=2000,
        title="Initial history: maximum articles",
        description="Import up to this many existing feed articles on the first successful poll (default 100). Use 0 to start with future arrivals only. This does not stop continuous polling.")
    initial_max_age_hours: float | None = Field(default=None, ge=.001, le=8760,
        title="Initial history: age limit (hours)",
        description="Optional publication-age limit for the first snapshot, combined with the article limit. Undated or unparseable dates are excluded when an age limit is set.")
    max_records: int | None = Field(default=None, ge=1, le=2000, title="Stop run after articles", description="Optional total arrival limit. Unlike initial history, reaching this limit ends the source.")
    max_duration_s: float | None = Field(default=None, ge=.1, le=86400, title="Stop run after seconds")
    dedup_capacity: int = Field(default=10000, ge=1, le=100000)

    @model_validator(mode="after")
    def public_url(self):
        from urllib.parse import urlsplit
        url = urlsplit(self.url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("feed URL must be HTTP(S), without credentials, query parameters or fragment")
        return self


class JetstreamSource(Strict):
    id: Id
    type: Literal["jetstream"]
    url: str = Field(default="wss://jetstream.us-east.bsky.network/xrpc/network.bsky.jetstream.subscribeEvents",
        max_length=2000, title="Jetstream v2 WebSocket URL")
    wanted_dids: list[Annotated[str, StringConstraints(pattern=r"^did:[a-z]+:[A-Za-z0-9._:%-]+$", max_length=512)]] = Field(
        default_factory=list, max_length=64, title="Account DIDs", description="Optional server-side account filter. Empty receives posts from all accounts.")
    cursor: int | None = Field(default=None, ge=0, le=999999999999999,
        description="Optional v2 sequence cursor on this endpoint. Omit for live arrivals. Reconnect uses the last consumed sequence within this run.")
    record_policy: Literal["create_only"] = Field(default="create_only",
        description="Only new text posts enter the pipeline. Updates and deletes are observed but do not revise records or retract rankings.")
    buffer_frames: int = Field(default=16, ge=1, le=64, title="Incoming frame buffer",
        description="Bounded WebSocket frame buffer, with downstream backpressure. Each message is limited to 1 MiB.")
    dedup_capacity: int = Field(default=10000, ge=1, le=100000)
    max_records: int | None = Field(default=None, ge=1, le=2000, title="Stop run after posts")
    max_duration_s: float | None = Field(default=None, ge=.1, le=86400, title="Stop run after seconds")

    @model_validator(mode="after")
    def supported_connection(self):
        from urllib.parse import urlsplit
        url = urlsplit(self.url)
        if (url.scheme not in {"ws", "wss"} or not url.hostname or url.username or url.password or url.query or url.fragment
                or url.path != "/xrpc/network.bsky.jetstream.subscribeEvents"):
            raise ValueError("use a Jetstream v2 ws(s) endpoint without credentials or query parameters; configure filters and cursor in their fields")
        if url.scheme == "ws" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("public Jetstream endpoints require wss; ws is supported only for localhost fixtures")
        if len(set(self.wanted_dids)) != len(self.wanted_dids):
            raise ValueError("account DIDs must be unique")
        return self


Source = Annotated[ReplaySource | FeedSource | JetstreamSource, Field(discriminator="type")]


class WatchParams(Strict):
    scope: Literal["landmark"]
    k: int = Field(ge=1, le=10)
    questions: list[Question] = Field(min_length=1, max_length=2)
    eligibility_threshold: float = Field(ge=0, le=1)
    publication: Literal["incremental_state"]

    @model_validator(mode="after")
    def unique_questions(self):
        if len({q.id for q in self.questions}) != len(self.questions) or len({q.question for q in self.questions}) != len(self.questions):
            raise ValueError("question IDs and texts must be unique")
        return self


class WindowParams(Strict):
    instruction: Text
    threshold: float = Field(ge=0, le=1)
    max_window_size: int | None = Field(default=None, ge=1, le=2000)


class TopKParams(Strict):
    scope: Literal["closed_window"]
    publication: Literal["window_close"]
    k: int = Field(ge=1, le=100)
    question: Text


class FilterParams(Strict):
    question: Text
    threshold: float = Field(ge=0, le=1)


class FilterStep(Strict):
    id: Id
    op: Literal["sem_filter"]
    model: Id
    params: FilterParams


class MapParams(Strict):
    instruction: Text
    input_fields: list[Id] = Field(min_length=1, max_length=32)
    output_fields: dict[Id, Literal["str", "int", "float", "bool"]] = Field(min_length=1, max_length=32)


class MapStep(Strict):
    id: Id
    op: Literal["sem_map"]
    model: Id
    params: MapParams


GROUP_FIELDS = {"group_id": "str", "group_name": "str", "group_description": "str"}


class GroupParams(Strict):
    instruction: Text
    input_fields: list[Id] = Field(min_length=1, max_length=32)
    max_groups: int = Field(ge=1, le=100)
    history_limit: int = Field(ge=1, le=2000)


class GroupStep(Strict):
    id: Id
    op: Literal["sem_group_by"]
    model: Id
    params: GroupParams


class AggregateParams(MapParams):
    """Many-to-one structured result; upstream identity lives in the envelope."""


class AggregateStep(Strict):
    id: Id
    op: Literal["sem_agg"]
    model: Id
    params: AggregateParams


class WindowStep(Strict):
    id: Id
    op: Literal["sem_window"]
    model: Id
    params: WindowParams


class TopKStep(Strict):
    id: Id
    op: Literal["sem_topk"]
    model: Id
    params: Annotated[WatchParams | TopKParams, Field(discriminator="scope")]


class Output(Strict):
    id: Id
    type: Literal["events"]


ScalarType = Literal["str", "int", "float", "bool"]


class ReferenceRow(Strict):
    id: Id
    value: dict[Id, str | int | float | bool] = Field(min_length=1, max_length=16)


class ReferenceInsert(Strict):
    op: Literal["insert"]
    before_input: int = Field(ge=0, le=1999)
    row: ReferenceRow


class ReferenceRemove(Strict):
    op: Literal["remove"]
    before_input: int = Field(ge=0, le=1999)
    entity_id: Id


ReferenceChange = Annotated[ReferenceInsert | ReferenceRemove, Field(discriminator="op")]


class ReferenceRelation(Strict):
    id: Id
    fields: dict[Id, ScalarType] = Field(min_length=1, max_length=16)
    max_rows: int = Field(ge=1, le=16)
    rows: list[ReferenceRow] = Field(max_length=16)
    changes: list[ReferenceChange] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def typed_rows(self):
        from .structured import validate_fields
        active = {}
        def insert(row):
            if row.id in active or len(active) >= self.max_rows:
                raise ValueError("duplicate reference identity or reference capacity exceeded")
            if set(row.value) != set(self.fields):
                raise ValueError("reference row must match its declared schema exactly")
            validate_fields(row.value, self.fields)
            if any(isinstance(v, str) and (not v.strip() or len(v) > 2000) for v in row.value.values()):
                raise ValueError("reference strings must be nonempty and at most 2000 characters")
            active[row.id] = row
        for row in self.rows:
            insert(row)
        previous = -1
        for change in self.changes:
            if change.before_input < previous:
                raise ValueError("reference changes must be ordered by before_input")
            previous = change.before_input
            if change.op == "insert":
                insert(change.row)
            elif change.entity_id not in active:
                raise ValueError("cannot remove an absent reference entity")
            else:
                del active[change.entity_id]
        return self


class RetrievalIntent(Strict):
    id: Id
    instruction: Text
    template_model: Id


class RouteParams(Strict):
    reference: Id
    intents: list[RetrievalIntent] = Field(min_length=1, max_length=4)
    threshold: float = Field(ge=0, le=1)


class RouteStep(Strict):
    id: Id
    op: Literal["cts_filter"]
    model: Id
    params: RouteParams


class RetrievalTopKParams(Strict):
    scope: Literal["closed_window"]
    publication: Literal["window_close"]
    route_step: Id
    k: int = Field(ge=1, le=100)


class RetrievalTopKStep(Strict):
    id: Id
    op: Literal["cts_topk"]
    model: Id
    params: RetrievalTopKParams


class JoinParams(Strict):
    left_on: list[Id] = Field(min_length=1, max_length=5)
    right_on: list[Id] = Field(min_length=1, max_length=5)
    similarity_threshold: float = Field(ge=-1, le=1)
    top_k_per_left: int | None = Field(default=None, ge=1, le=64)
    mode: Literal["finite_batch"]


class JoinStep(Strict):
    id: Id
    op: Literal["sem_join"]
    model: Id
    params: JoinParams


# Reference routing is an explicit executable family, with a bounded inline side input.
Step = Annotated[TopKStep | WindowStep | FilterStep | MapStep | AggregateStep |
                 GroupStep | RouteStep | RetrievalTopKStep | JoinStep, Field(discriminator="op")]


class HistoryRetention(Strict):
    server_events: int = Field(default=2000, ge=1, le=50000, title="Server retained events", description="Inspection event tail per run; cumulative statistics and current operator state do not expire.")
    browser_events: int = Field(default=1000, ge=1, le=50000, title="Browser retained events", description="Local inspection tail; independent of source initial-import limits.")


class PipelineSpec(Strict):
    schema_version: Literal["pipeline.v2"]
    source: Source
    history: HistoryRetention = Field(default_factory=HistoryRetention)
    right_source: Source | None = None
    references: ReferenceRelation | None = None
    models: dict[Id, Model] = Field(min_length=1, max_length=16)
    steps: list[Step] = Field(min_length=1, max_length=16)
    output: Output

    @model_validator(mode="before")
    @classmethod
    def current_authoring_version(cls, value):
        if isinstance(value, dict) and value.get("schema_version") == "pipeline.v1":
            raise ValueError("pipeline.v1 is historical; convert authoring JSON explicitly with: python -m vectraflow.pipeline convert-v1 INPUT.json > OUTPUT.v2.json")
        return value

    @model_validator(mode="after")
    def executable(self):
        ops = [s.op for s in self.steps]
        if "sem_join" in ops or self.right_source is not None:
            if ops != ["sem_join"] or self.right_source is None or self.references is not None:
                raise ValueError("sem_join requires exactly two replay sources and one finite join step")
            step = self.steps[0]
            if self.source.type != "replay" or self.right_source.type != "replay":
                raise ValueError("sem_join requires exactly two replay sources")
            if max(self.source.count, self.right_source.count) > 64:
                raise ValueError("finite join permits at most 64 records on each side")
            ids = [self.source.id, self.right_source.id, step.id, self.output.id]
            if len(set(ids)) != len(ids):
                raise ValueError("join source, step and output IDs must be distinct")
            if set(self.models) != {step.model} or self.models[step.model].backend != "embedding":
                raise ValueError("sem_join requires exactly its declared embedding model")
            if len(step.params.left_on) != len(step.params.right_on):
                raise ValueError("join key counts must match")
            for fields in [step.params.left_on, step.params.right_on]:
                if len(set(fields)) != len(fields) or any(ARTICLE_FIELDS.get(k) != "str" for k in fields):
                    raise ValueError("join fields must be unique declared text fields")
            return self
        if self.source.type == "replay" and self.source.count == 0:
            raise ValueError("empty sources are supported only by finite joins")
        input_type = "article.v1"
        fields = dict(ARTICLE_FIELDS)
        for i, step in enumerate(self.steps):
            contract = operator_contract(step)
            if input_type != contract["input_type"]:
                raise ValueError(f"{step.id} requires {contract['input_type']}; upstream produces {input_type}")
            input_type = contract["output_type"]
            if self.source.type != "replay" and step.op == "sem_window" and step.params.max_window_size is None:
                raise ValueError("external sources require an explicit max_window_size")
            if step.op in {"sem_map", "sem_agg", "sem_group_by"}:
                params = step.params
                if len(set(params.input_fields)) != len(params.input_fields) or not set(params.input_fields) <= fields.keys():
                    raise ValueError(f"{step.id}: input_fields must be unique existing upstream fields")
                if step.op == "sem_group_by":
                    if fields.keys() & GROUP_FIELDS.keys():
                        raise ValueError("sem_group_by cannot overwrite upstream group fields")
                    fields.update(GROUP_FIELDS)
                elif step.op == "sem_map":
                    if set(params.output_fields) & (fields.keys() | {"input_ids"}):
                        raise ValueError(f"{step.id}: output_fields cannot overwrite upstream or lineage fields")
                    fields.update(params.output_fields)
                elif not i or self.steps[i - 1].op != "sem_window" or self.steps[i - 1].params.max_window_size is None:
                    raise ValueError("sem_agg requires an upstream sem_window with explicit max_window_size")
        resolve_runtime_groups(self.steps)
        ids = [self.source.id, *(s.id for s in self.steps), self.output.id]
        if len(set(ids)) != len(ids):
            raise ValueError("source, step and output IDs must be unique")
        routes = [s for s in self.steps if s.op == "cts_filter"]
        template_models = set()
        if routes:
            route = routes[0]
            if len(routes) != 1 or self.references is None or route.params.reference != self.references.id:
                raise ValueError("cts_filter requires its declared reference relation")
            if self.references.id in ids:
                raise ValueError("reference relation ID must be distinct from stream step IDs")
            if self.source.type != "replay":
                raise ValueError("reference routing currently requires a finite replay source")
            if any(c.before_input >= self.source.count for c in self.references.changes):
                raise ValueError("reference changes must precede an arrival in this source slice")
            if len({intent.id for intent in route.params.intents}) != len(route.params.intents):
                raise ValueError("retrieval intent IDs must be unique")
            template_models = {intent.template_model for intent in route.params.intents}
            if any(name not in self.models or self.models[name].backend != "generative" for name in template_models):
                raise ValueError("retrieval templates require a generative model")
            if self.steps[-1].op == "cts_topk":
                if self.steps[-1].params.route_step != route.id or self.steps[-2].params.max_window_size is None:
                    raise ValueError("cts_topk requires its route step and an explicitly bounded window")
        elif self.references is not None:
            raise ValueError("unused reference relation")
        if {s.model for s in self.steps} | template_models != set(self.models):
            raise ValueError("all model references must exist; unused models are rejected")
        for step in self.steps:
            if self.models[step.model].backend not in OPERATORS[step.op]["backends"]:
                raise ValueError(f"unsupported backend for {step.op}")
        return self


def executable_plan(spec: PipelineSpec | dict) -> dict:
    """Canonical resolved display contract; no endpoint, credentials or inference."""
    spec = PipelineSpec.model_validate_json(spec.model_dump_json()) if isinstance(spec, PipelineSpec) else PipelineSpec.model_validate(spec)
    raw = spec.model_dump()
    digest = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if spec.steps[0].op == "sem_join":
        return join_plan(spec, raw, digest)
    runtime_groups = []
    for group in resolve_runtime_groups(spec.steps):
        ids = [spec.steps[i].id for i in group["indices"]]
        runtime_groups.append({"id": ids[0], "implementation": group["implementation"], "step_ids": ids})
    steps = []
    fields = dict(ARTICLE_FIELDS)
    for step in spec.steps:
        contract = operator_contract(step)
        node = next(g["id"] for g in runtime_groups if step.id in g["step_ids"])
        binding = {"node_id": node, **{k: contract[k] for k in ("role", "implementation", "adapter") if k in contract}}
        schemas = {}
        if step.op in {"sem_map", "sem_filter", "sem_group_by"}:
            schemas["input_schema"] = dict(fields)
            if step.op == "sem_map":
                fields.update(step.params.output_fields)
            if step.op == "sem_group_by":
                fields.update(GROUP_FIELDS)
            schemas["output_schema"] = dict(fields)
        elif step.op == "sem_topk" and step.params.scope == "landmark":
            schemas["input_schema"] = dict(fields)
            schemas["output_schema"] = {"processed": "int", "rankings": "object", "input_ids": "array",
                                        "trigger_article_id": "str", "arrival_to_emission_s": "float"}
        elif step.op == "cts_filter":
            schemas["input_schema"] = dict(fields)
            schemas["output_schema"] = {**fields, "reference_matches": "array"}
            binding["reference_relation_id"] = spec.references.id
            binding["template_models"] = [intent.template_model for intent in step.params.intents]
            schemas["reference_binding"] = spec.references.model_dump()
            schemas["template_requires"] = ["generate.structured"]
        elif step.op == "cts_topk":
            schemas["output_schema"] = {"window_id": "str", "input_ids": "array", "rankings": "array"}
        elif step.op == "sem_agg":
            schemas["input_schema"] = dict(fields)
            schemas["output_schema"] = {"window_id": "str", "count": "int", "input_ids": "array",
                                         "value": dict(step.params.output_fields)}
        steps.append({**step.model_dump(), **schemas, "label": contract["label"], "binding": binding,
                      **{k: contract[k] for k in ("requires", "emission", "retention", "input_type", "output_type")},
                      **({"window_scope": step.params.scope, "publication": step.params.publication} if step.op in {"sem_topk", "cts_topk"} else {})})
    runtime_nodes = [{"id": spec.source.id, "implementation": "SourceOp", "adapter": "TraceSource", "record_source": {"replay": "ReplayRecords", "rss": "RSSRecords", "jetstream": "JetstreamRecords"}[spec.source.type]},
                     *runtime_groups, {"id": spec.output.id, "implementation": "TraceSink"}]
    return {
        "schema_version": "pipeline.plan.v1", "spec_sha256": digest, "spec": raw,
        "steps": steps,
        "logical_edges": [[a, b] for a, b in zip([spec.source.id, *(s.id for s in spec.steps)], [*(s.id for s in spec.steps), spec.output.id])],
        "runtime_nodes": runtime_nodes,
        "runtime_edges": [[a["id"], b["id"]] for a, b in zip(runtime_nodes, runtime_nodes[1:])],
        "source_contract": {"output_type": "article.v1", "record_schema": dict(ARTICLE_FIELDS),
                            "metadata": ["provenance", "_arrival_monotonic_s"]},
        "source_order": ("Jetstream v2 sequence order; new post creates only" if spec.source.type == "jetstream" else
                         "feed document order on first observation; bounded identity deduplication" if spec.source.type == "rss" else
                         "publication date, stable ties" if spec.source.dataset == "w2e_cuba" else "original file order"),
        "score_meaning": "model relevance score; not calibrated confidence",
        "execution": {"rss": "HTTP polling through ExecutionGraph", "jetstream": "server-side WebSocket through ExecutionGraph", "replay": "finite paced in-memory replay through ExecutionGraph"}[spec.source.type],
        "source_lifecycle": "continuous_until_cancelled" if spec.source.type != "replay" and spec.source.max_records is None and spec.source.max_duration_s is None else "bounded",
    }


def join_plan(spec, raw, digest):
    """Two explicit replay inputs; no implicit or unvalidated graph edges."""
    step = spec.steps[0]
    contract = operator_contract(step)
    binding = {"node_id": step.id, "role": contract["role"], "implementation": contract["implementation"],
               "adapter": contract["adapter"], "inputs": {"left": spec.source.id, "right": spec.right_source.id}}
    fields = {**ARTICLE_FIELDS, "original_id": "str", "source_id": "str"}
    planned = {**step.model_dump(), "label": contract["label"], "binding": binding,
        "input_schema": {"left": dict(fields), "right": dict(fields)},
        "output_schema": {"left": {**ARTICLE_FIELDS, "original_id": "str", "source_id": "str"},
                          "right": {**ARTICLE_FIELDS, "original_id": "str", "source_id": "str"}, "similarity": "float"},
        **{k: contract[k] for k in ("requires", "emission", "retention", "input_type", "output_type")}}
    sources = [{"id": source.id, "label": f"{side.title()} replay source", "op": source.type,
                "params": source.model_dump(), "output_type": "article.v1", "output_schema": dict(fields), "binding": {"implementation": "SourceOp", "adapter": "JoinReplaySource", "side": side}}
               for side, source in [("left", spec.source), ("right", spec.right_source)]]
    output = {"id": spec.output.id, "label": "Event output", "op": spec.output.type,
              "params": spec.output.model_dump(), "binding": {"implementation": "TraceSink"}}
    edges = [[spec.source.id, step.id], [spec.right_source.id, step.id], [step.id, spec.output.id]]
    nodes = [{"id": s["id"], **s["binding"]} for s in sources] + [
        {"id": step.id, "implementation": "TracedBatchJoin", "step_ids": [step.id]},
        {"id": spec.output.id, "implementation": "TraceSink"}]
    return {"schema_version": "pipeline.plan.v1", "spec_sha256": digest, "spec": raw,
            "steps": [planned], "logical_nodes": [*sources, planned, output],
            "logical_edges": edges, "runtime_nodes": nodes, "runtime_edges": edges,
            "source_order": "independent finite replays; join starts after both source EOFs",
            "score_meaning": "cosine similarity of normalized embeddings; not calibrated confidence",
            "execution": "finite two-source materialization through maintained BatchJoinOp and ExecutionGraph"}
