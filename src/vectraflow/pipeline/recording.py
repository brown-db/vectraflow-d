"""Portable fixed playback of a completed live Studio capture; no execution."""

from copy import deepcopy
import hashlib
import json
import re


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def recording(snapshot, *, capture_id, title, launch_pins=None, forbidden_values=()):
    """Preserve exact public events and provenance; reject incomplete/fake captures.

    Launch pins supplement, never replace, native checkpoint attestation. Callers
    provide only public model/revision pins, never raw launcher commands or cards.
    """
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,127}", capture_id):
        raise ValueError("invalid capture ID")
    if snapshot.get("schema_version") != "pipeline.snapshot.v1":
        raise ValueError("unsupported snapshot")
    if snapshot.get("status") != "completed" or not snapshot.get("cleanup_complete"):
        raise ValueError("only completed, cleaned captures can be published")
    events = snapshot["events"]
    if not events or snapshot["seq"] != len(events):
        raise ValueError("incomplete event prefix")
    if any(e["seq"] != i or e["run_id"] != snapshot["run_id"] or
           e["schema_version"] != "pipeline.events.v1" for i, e in enumerate(events, 1)):
        raise ValueError("event identity/sequence mismatch")
    if not any(e["type"] == "completed" for e in events) or events[-1]["type"] != "cleanup_complete":
        raise ValueError("incomplete lifecycle")
    if any(e["type"] in {"failed", "cancelled", "operator_error"} or
           e["data"].get("outcome") == "error" for e in events) or snapshot.get("errors"):
        raise ValueError("failed captures are diagnostic artifacts, not successful playback")
    provenance = snapshot["provenance"]
    if not provenance or provenance.get("synthetic_decisions") is not False or any(
        p["backend"] == "fake" for p in snapshot["plan"]["spec"]["models"].values()
    ):
        raise ValueError("recording requires exclusively live model profiles")
    if not provenance.get("models") or any(
        p.get("mode", p.get("execution")) != "live" for p in provenance["models"].values()
    ):
        raise ValueError("missing live model provenance")
    if any(b["elapsed_s"] < a["elapsed_s"] for a, b in zip(events, events[1:])):
        raise ValueError("nonmonotonic playback timing")
    if provenance["spec_sha256"] != snapshot["plan"]["spec_sha256"]:
        raise ValueError("plan provenance mismatch")
    # Prevent accidental inclusion of server settings or private launch metadata.
    private_keys = {"api_key", "authorization", "jev_api_key", "base_url", "jev_url",
                    "generative_url", "embedding_url", "endpoint", "command", "env"}

    def check(value):
        if isinstance(value, dict):
            if any(str(k).lower() in private_keys for k in value):
                raise ValueError("private configuration in public recording")
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)

    result = {"schema_version": "pipeline.recording.v1", "capture_id": capture_id,
              "title": title, "execution": "recorded", "original_execution": "live",
              "can_execute_edited_spec": False, "timing": "original event elapsed_s; no retiming",
              "duration_s": events[-1]["elapsed_s"],
              "snapshot_sha256": hashlib.sha256(encoded(snapshot)).hexdigest(),
              "launch_pins": deepcopy(launch_pins or {}), "snapshot": deepcopy(snapshot)}
    check(result)
    raw = encoded(result)
    if any(value and str(value).encode() in raw for value in forbidden_values):
        raise ValueError("private endpoint or path in public recording")
    return result


def save_recording(folder, snapshot, **kwargs):
    """Write an immutable JSON asset and return its website manifest entry."""
    value = recording(snapshot, **kwargs)
    raw = encoded(value)
    folder.mkdir(parents=True, exist_ok=True)
    filename = value["capture_id"] + ".json"
    with (folder / filename).open("xb") as writer:
        writer.write(raw)
    return {"capture_id": value["capture_id"], "title": value["title"], "file": filename,
            "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
            "run_id": snapshot["run_id"], "counts": deepcopy(snapshot["counts"]),
            "duration_s": value["duration_s"], "execution": "recorded",
            "original_execution": "live", "can_execute_edited_spec": False}
