from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

def _tuple_identity(tuple_data: dict):
    """Stable identity for OR-across-prompts dedup."""
    if "__id__" in tuple_data:
        return ("__id__", tuple_data["__id__"])
    if "id" in tuple_data:
        return ("id", tuple_data["id"])
    return ("obj", id(tuple_data))


def expand_prompt_template(
    values: List[str],
    template: Union[str, List[str]],
    *,
    kind: str,
) -> List[str]:
    """Pair standing queries with values in the given order.

    A string is formatted with ``{value}`` once per entity (SP). A list is
    one ready-made prompt per value. Either way the i-th prompt belongs to
    ``values[i]`` — callers must not sort one side independently of the other.
    """
    if isinstance(template, str):
        return [template.format(value=value) for value in values]
    if isinstance(template, list):
        if len(template) != len(values):
            raise ValueError(
                f"Number of {kind} prompts ({len(template)}) must match "
                f"number of values ({len(values)})"
            )
        return list(template)
    raise ValueError(
        f"{kind} template must be either a string (with {{value}}) "
        "or a list of strings (one prompt per value)"
    )


def resolve_standing_prompts(
    values: List[str],
    filter_instruction_template: Union[str, List[str], None],
    yaml_path: Optional[str],
    mode: Optional[str],
    *,
    kind: str = "filter",
) -> Tuple[List[str], Optional[Any]]:
    """Build one standing prompt per value. Returns ``(prompts, registry)``."""
    if yaml_path:
        try:
            from vectraflow.prompt_registry.registry import PromptRegistry
            from vectraflow.prompt_registry.composer import compose_prompt_from_registry

            registry = PromptRegistry(yaml_path)
            prompts: List[str] = []
            for value in values:
                if not registry.has_category(value):
                    raise ValueError(f"Category '{value}' not found in YAML configuration")
                try:
                    prompts.append(compose_prompt_from_registry(registry, value, mode))
                except Exception as e:
                    raise ValueError(f"Failed to compose prompt for category '{value}': {e}")
            return prompts, registry
        except ImportError:
            raise ImportError(
                "YAML support requires vectraflow.prompt_registry module. "
                "Install required dependencies."
            )
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Failed to load YAML configuration from '{yaml_path}': {e}")
    if filter_instruction_template is not None:
        return (
            expand_prompt_template(values, filter_instruction_template, kind=kind),
            None,
        )
    raise ValueError("Either yaml_path or an instruction template must be provided")


def standing_prompt_info(op: Any) -> Dict:
    info = {
        "values": op.values,
        "prompt_count": len(op.prompts),
        "source": "yaml" if op.yaml_path else "template",
    }
    if op.yaml_path:
        info.update({
            "yaml_path": op.yaml_path,
            "mode": op.mode or "category_default",
        })
    return info


def _unique_kept(tuples: List[dict], matched: Sequence[bool]) -> Optional[List[dict]]:
    unique_results = []
    seen = set()
    for tuple_data, keep in zip(tuples, matched):
        if not keep:
            continue
        key = _tuple_identity(tuple_data)
        if key in seen:
            continue
        seen.add(key)
        unique_results.append(tuple_data)
    return unique_results if unique_results else None


def _tuple_log_id(tuple_data: dict) -> str:
    return str(
        tuple_data.get("id")
        or tuple_data.get("tweet_id")
        or tuple_data.get("__id__")
        or ""
    )


def group_routed_prompt_indices(
    tuples: List[dict],
    similarities,
    n_prompts: int,
    route_one: Callable[[Sequence[float], dict], Sequence[int]],
) -> Tuple[Dict[int, List[int]], List[List[int]]]:
    """Group tuple indexes by the standing prompt that should score them.

    ``similarities is None`` admits every prompt. Otherwise ``route_one``
    receives that tuple's similarity row.
    """
    routed_by_prompt: Dict[int, List[int]] = {i: [] for i in range(n_prompts)}
    per_tuple: List[List[int]] = []
    for tuple_idx, tuple_data in enumerate(tuples):
        if similarities is None:
            prompt_idxs = list(range(n_prompts))
        else:
            prompt_idxs = list(
                route_one(
                    [float(score) for score in similarities[tuple_idx]],
                    tuple_data,
                )
            )
        per_tuple.append(prompt_idxs)
        for prompt_idx in prompt_idxs:
            routed_by_prompt[prompt_idx].append(tuple_idx)
    return routed_by_prompt, per_tuple
