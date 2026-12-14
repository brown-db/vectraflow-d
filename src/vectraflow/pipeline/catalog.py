"""Small executable catalog. Adding metadata does not enable an operator."""

OPERATORS = {
    "sem_join": {
        "description": "Matches records from two finite replay sources after both sources finish.",
        "label": "Finite semantic join", "parameter_schema": "JoinParams",
        "requires": ["embed.text"], "backends": ["embedding"],
        "role": "finite_join", "implementation": "BatchJoinOp/EmbeddingBatchJoinImpl", "adapter": "TracedBatchJoin",
        "input_type": "article_pair.v1", "output_type": "joined_pair.v1",
        "emission": "inner matched pairs after both source EOFs; inclusive cosine threshold; optional per-left top-k",
        "retention": "at most 64 records per side and 4096 pairs; tables/matrix cleared on completion or cancellation; finite batch only",
    },
    "cts_filter": {
        "description": "Matches each arriving record against a configured set of reference entities.",
        "label": "Reference-bound continuous filter", "parameter_schema": "RouteParams",
        "requires": ["decision.noul"], "backends": ["fake", "jev"],
        "role": "reference_router", "implementation": "CtsJevFilterOp", "adapter": "TracedReferenceRoute",
        "input_type": "article.v1", "output_type": "article.v1",
        "emission": "per-entity matches on every arrival, including overlapping routes; one annotated envelope per input",
        "retention": "bounded reference catalog; generated template per intent/schema; insert/remove binds without generation",
    },
    "cts_topk": {
        "description": "Ranks routed candidates per generated reference-bound question at window close; reuses the filter intent and bound question.",
        "label": "Reference window top-k", "parameter_schema": "RetrievalTopKParams",
        "requires": ["decision.noul"], "backends": ["fake", "jev"],
        "role": "window_function", "implementation": "CtsJevTopKOp/PromptMinHeaps", "adapter": "TracedReferenceTopK",
        "input_type": "window.v1", "output_type": "reference_rankings.v1",
        "emission": "independent per-prompt ranked lists at window close, including empty lists; EOF flush",
        "retention": "bounded upstream window; per-window maintained heaps/evaluation state reset; retired prompts excluded as of last window member",
    },
    "sem_group_by": {
        "description": "Dynamic generative grouping over a bounded catalog. Static Jev grouping is available only in the Python operator API, not pipeline.v2 or Studio.",
        "label": "Dynamic semantic group-by", "parameter_schema": "GroupParams",
        "requires": ["generate.structured"], "backends": ["generative"],
        "role": "group_by", "implementation": "LLMGroupByOp/DynamicLLMGroupByImpl", "adapter": "TracedGroupBy",
        "input_type": "article.v1", "output_type": "article.v1",
        "emission": "one labeled record per arrival; stable run-local group ID; catalog event on creation",
        "retention": "hard max_groups (overflow fails); last history_limit evaluation rows; no renames, merges or eviction",
    },
    "sem_agg": {
        "description": "Generates one structured summary for each closed window.",
        "label": "Window aggregate", "parameter_schema": "AggregateParams",
        "requires": ["generate.structured"], "backends": ["generative"],
        "role": "window_function", "implementation": "LLMAggWindowFunction", "adapter": "TracedWindowAggregate",
        "input_type": "window.v1", "output_type": "window_aggregate.v1",
        "emission": "one typed aggregate per nonempty completed window; final partial window flushed at EOF",
        "retention": "fresh maintained aggregate state per window; bounded window required; no incremental summaries",
    },
    "sem_map": {
        "description": "Adds structured fields to each record using a generative model, preserving its text and identity.",
        "label": "Semantic map", "parameter_schema": "MapParams",
        "requires": ["generate.structured"], "backends": ["generative"],
        "role": "map", "implementation": "MapOp", "adapter": "TracedMap",
        "input_type": "article.v1", "output_type": "article.v1",
        "emission": "one enriched record per arrival; typed fields added without replacing upstream fields",
        "retention": "stateless; only selected input fields are sent to the generative model",
    },
    "sem_filter": {
        "description": "Passes through records that meet a relevance threshold for your question.",
        "label": "Semantic filter (fixed question)", "parameter_schema": "FilterParams",
        "requires": ["decision.noul"], "backends": ["fake", "jev"],
        "role": "filter", "implementation": "CtsJevFilterOp", "adapter": "TracedFilter",
        "input_type": "article.v1", "output_type": "article.v1",
        "emission": "unchanged matching article per arrival; inclusive score >= threshold",
        "retention": "one standing question per run; no article accumulation or EOF collection",
    },
    "sem_window": {
        "description": "Groups consecutive records into a window using semantic continuity and a size limit. The next operator processes each closed window.",
        "label": "Semantic window", "parameter_schema": "WindowParams",
        "input_type": "article.v1", "output_type": "window.v1",
        "requires": ["decision.noul"], "backends": ["fake", "jev"],
        "role": "window_assigner", "implementation": "TumblingJevSemanticWindow",
        "emission": "window closes on semantic cut, capacity or EOF",
        "retention": "one tumbling window; no overlap",
    },
    "sem_topk": {
        "label": "Semantic top-k", "parameter_schema": "SemanticTopKParams",
        "description": "Ranks fixed user-written questions over a landmark window or each closed window. Scope selects the existing publication and ranking contract.",
        "requires": ["decision.noul"], "backends": ["fake", "jev"],
        "variants": {
            "landmark": {
                "description": "Keeps the best matching records since the run started. Rankings update as records arrive, without expiry.",
                "label": "Semantic top-k · landmark", "parameter_schema": "WatchParams",
                "input_type": "article.v1", "output_type": "ranking_progress.v1",
                "requires": ["decision.noul"], "backends": ["fake", "jev"],
                "role": "persistent_selector", "implementation": "CtsJevTopKOp", "adapter": "PublishTopK",
                "emission": "incremental ranking changes; native EOF collection is not used",
                "retention": "best matching since run start; no expiry; fresh selector per run",
            },
            "closed_window": {
                "description": "Selects the best records separately within each closed window. Ranking starts fresh for every window.",
                "label": "Semantic top-k · closed window", "parameter_schema": "TopKParams",
                "input_type": "window.v1", "output_type": "window_selection.v1",
                "requires": ["decision.noul"], "backends": ["fake", "jev"],
                "role": "window_function", "implementation": "JevTopKWindowFunction",
                "emission": "selected posts per completed window",
                "retention": "selector reset per window",
            },
        },
    },
}

# Runtime groups explicitly describe logical steps sharing a physical operator.
COMPOSITIONS = {
    ("sem_join",): [{"indices": [0], "implementation": "TracedBatchJoin"}],
    ("cts_filter",): [{"indices": [0], "implementation": "TracedReferenceRoute"}],
    ("cts_filter", "sem_window", "cts_topk"): [
        {"indices": [0], "implementation": "TracedReferenceRoute"},
        {"indices": [1, 2], "implementation": "WindowedOp"}],
    ("sem_group_by",): [{"indices": [0], "implementation": "TracedGroupBy"}],
    ("sem_map",): [{"indices": [0], "implementation": "TracedMap"}],
    ("sem_filter",): [{"indices": [0], "implementation": "TracedFilter"}],
    ("sem_topk",): [{"indices": [0], "implementation": "PublishTopK"}],
    ("sem_window", "sem_topk"): [{"indices": [0, 1], "implementation": "WindowedOp"}],
    ("sem_window", "sem_agg"): [{"indices": [0, 1], "implementation": "WindowedOp"}],
}


def operator_contract(step):
    """Resolve the public top-k family to its existing mode-specific contract."""
    contract = OPERATORS[step.op]
    if step.op == "sem_topk":
        return {**{k: v for k, v in contract.items() if k != "variants"},
                **contract["variants"][step.params.scope]}
    return contract


def runtime_groups(steps):
    """Resolve typed ports and scopes before binding maintained runtime nodes."""
    ops = tuple(s.op for s in steps)
    # Reference retrieval retains exactly its existing special compositions.
    if "cts_filter" in ops or "cts_topk" in ops or "sem_join" in ops:
        if ops not in {("sem_join",), ("cts_filter",),
                      ("cts_filter", "sem_window", "cts_topk")}:
            raise ValueError("unsupported reference retrieval or finite join composition")
        return COMPOSITIONS[ops]
    groups = []
    port = "article.v1"
    i = 0
    while i < len(steps):
        step = steps[i]
        contract = operator_contract(step)
        if contract["input_type"] != port:
            raise ValueError(f"{step.op} requires {contract['input_type']}; upstream produces {port}")
        if step.op == "sem_window":
            if i + 1 >= len(steps) or steps[i + 1].op not in {"sem_topk", "sem_agg"}:
                raise ValueError("unsupported composition: sem_window requires closed-window sem_topk or sem_agg")
            consumer = operator_contract(steps[i + 1])
            if consumer["input_type"] != "window.v1":
                raise ValueError("sem_window requires a closed-window consumer, not landmark top-k")
            groups.append({"indices": [i, i + 1], "implementation": "WindowedOp"})
            port = consumer["output_type"]
            i += 2
        elif step.op in {"sem_filter", "sem_map", "sem_group_by", "sem_topk"}:
            groups.append({"indices": [i], "implementation": contract["adapter"]})
            port = contract["output_type"]
            i += 1
        else:
            raise ValueError(f"unsupported composition: {step.op} requires its special runtime binding")
    return groups
