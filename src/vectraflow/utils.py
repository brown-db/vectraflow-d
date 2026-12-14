import os
import json
import re
from typing import Optional, Union, Dict, List, Any, Tuple


def resolve_env_var(env_key: str, default_val: Optional[str] = None) -> str:
    """Resolve environment variable with optional default value."""
    if env_key in os.environ and os.environ[env_key]:
        return os.environ[env_key]
    elif default_val is not None:
        return default_val
    else:
        raise ValueError(f"Environment variable '{env_key}' not found, default value not provided")


def create_fallback_output(output_schema: dict) -> dict:
    """Create fallback output when JSON parsing fails."""
    fallback = {}
    for key, value_type in output_schema.items():
        if key == "__id__":
            fallback[key] = "fallback_id"
        elif value_type == str:
            fallback[key] = "<parsing_error>"
        elif value_type == int:
            fallback[key] = 0
        elif value_type == float:
            fallback[key] = 0.0
        elif value_type == bool:
            fallback[key] = False
        else:
            fallback[key] = None
    return fallback


def _extract_json_from_text(raw: str):
    """Try to extract a single JSON object or array from text (e.g. markdown, trailing text, reasoning)."""
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    # 1) Try ```json ... ``` or ``` ... ```
    for marker in ("```json", "```"):
        start = s.find(marker)
        if start != -1:
            start = s.find("\n", start) + 1 if s.find("\n", start) != -1 else start + len(marker)
            end = s.find("```", start)
            if end != -1:
                try:
                    return json.loads(s[start:end].strip())
                except json.JSONDecodeError:
                    pass
    # 2) Find first balanced { ... } or [ ... ]
    for open_char, close_char in ("{", "}"), ("[", "]"):
        i = s.find(open_char)
        if i == -1:
            continue
        depth = 0
        for j in range(i, len(s)):
            if s[j] == open_char:
                depth += 1
            elif s[j] == close_char:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[i : j + 1])
                    except json.JSONDecodeError:
                        break
        else:
            continue
    return None


def _try_first_line_json(raw: str):
    """Try parsing the first line as a single JSON object (model often returns JSON then explanation)."""
    if not raw or not isinstance(raw, str):
        return None
    first = raw.strip().split("\n")[0].strip()
    if not first.startswith("{") or not first.endswith("}"):
        return None
    try:
        return json.loads(first)
    except json.JSONDecodeError:
        return None


def _salvage_truncated_json(raw: str, output_schema: dict):
    """
    Try to parse JSON that was truncated (e.g. "Unterminated string").
    Attempts: close an open string and the object, or add missing numeric and close.
    """
    if not raw or not raw.strip().startswith("{"):
        return None
    s = raw.strip()
    # Try closing an unterminated string then the object: raw + "}
    try:
        return json.loads(s + '"}')
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(s + '}')
    except json.JSONDecodeError:
        pass
    # Try adding missing number for last key (e.g. "impact_score":  -> 0)
    if s.rstrip().endswith('"') or s.rstrip().endswith(":"):
        try:
            return json.loads(s + "0}")
        except json.JSONDecodeError:
            pass
    return None


def _json_without_control_chars(raw_output: str):
    """Qwen sometimes emits a raw newline inside a JSON string."""
    if not raw_output:
        return None
    cleaned = raw_output.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    if cleaned == raw_output:
        return None
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def parse_json(raw_output: str, output_schema: dict, batch_size: int = 1, return_success_flag: bool = False) -> Union[Union[dict, List[dict]], Tuple[Union[dict, List[dict]], bool]]:
    try:
        result = json.loads(raw_output)
        return (result, True) if return_success_flag else result
    except json.JSONDecodeError:
        cleaned = _json_without_control_chars(raw_output)
        if cleaned is not None:
            return (cleaned, True) if return_success_flag else cleaned
        # Fallback: try to extract JSON from surrounding text (reasoning, markdown, truncation)
        extracted = _extract_json_from_text(raw_output)
        if extracted is not None:
            return (extracted, True) if return_success_flag else extracted
        # Fallback: first line only (model often returns one-line JSON then long explanation)
        if batch_size == 1 and "\n" in (raw_output or "").strip():
            first_line_obj = _try_first_line_json(raw_output)
            if first_line_obj is not None and isinstance(first_line_obj, dict):
                return (first_line_obj, True) if return_success_flag else first_line_obj
        # Fallback: salvage truncated JSON (API returned cut-off response, e.g. "Unterminated string at column 45")
        if batch_size == 1:
            salvaged = _salvage_truncated_json(raw_output, output_schema)
            if salvaged is not None and isinstance(salvaged, dict):
                return (salvaged, True) if return_success_flag else salvaged
        if return_success_flag:
            return None, False
        else:
            raise ValueError(f"JSON parsing failed for batch size {batch_size}")

# Convenience functions
def parse_json_gracefully(raw_output: str, output_schema: dict, batch_size: int = 1) -> Union[dict, List[dict]]:
    """Parse JSON with fallback strategies."""
    return parse_json(raw_output, output_schema, batch_size, return_success_flag=False)


def parse_json_gracefully_with_flag(raw_output: str, output_schema: dict, batch_size: int = 1) -> Tuple[Union[dict, List[dict]], bool]:
    """Parse JSON with fallback strategies and return success flag."""
    return parse_json(raw_output, output_schema, batch_size, return_success_flag=True)