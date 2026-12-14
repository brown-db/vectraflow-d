"""Explicit, one-way conversion of authoring configurations; never run evidence."""

from copy import deepcopy

LEGACY_OPS = {
    "cts_filter": "sem_filter", "cts_topk": "sem_topk",
    "cts_route": "cts_filter", "cts_window_topk": "cts_topk",
    **{op: op for op in ("sem_map", "sem_group_by", "sem_window", "sem_topk", "sem_agg", "sem_join")},
}


def convert_v1_shape(configuration: dict) -> dict:
    """Translate a v1 authoring shape for dependency-free static packaging.

    Only the old authoring shape is accepted. Snapshots, plans and recordings
    are evidence and must not be passed through this converter.
    """
    if not isinstance(configuration, dict) or configuration.get("schema_version") != "pipeline.v1":
        raise ValueError("conversion requires a pipeline.v1 authoring configuration, not execution evidence")
    result = deepcopy(configuration)
    result["schema_version"] = "pipeline.v2"
    steps = result.get("steps")
    if not isinstance(steps, list):
        raise ValueError("configuration requires a steps list")
    for step in steps:
        if not isinstance(step, dict) or step.get("op") not in LEGACY_OPS or not isinstance(step.get("params"), dict):
            raise ValueError("unsupported pipeline.v1 authoring step")
        old = step["op"]
        params = step["params"]
        if "scope" in params or (old in {"sem_topk", "cts_window_topk"} and "publication" in params):
            raise ValueError("v2 scope/publication fields are not valid in a v1 configuration")
        step["op"] = LEGACY_OPS[old]
        if old == "cts_topk":
            params["scope"] = "landmark"
        elif old in {"sem_topk", "cts_window_topk"}:
            params.update(scope="closed_window", publication="window_close")
    return result


def convert_v1(configuration: dict) -> dict:
    """Return a fully validated v2 draft without mutating the original."""
    from .spec import PipelineSpec

    result = convert_v1_shape(configuration)
    PipelineSpec.model_validate(result)
    return result
