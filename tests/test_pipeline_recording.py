"""Recording integrity checks use schema examples, not live-model evidence."""

from copy import deepcopy
import hashlib
import json

import pytest

from vectraflow.pipeline.recording import encoded, recording, save_recording


def snapshot():
    events = [{"schema_version": "pipeline.events.v1", "run_id": "example", "seq": i,
               "type": kind, "elapsed_s": float(i), "data": {}}
              for i, kind in enumerate(["run_created", "run_started", "completed", "cleanup_complete"], 1)]
    return {"schema_version": "pipeline.snapshot.v1", "run_id": "example", "status": "completed",
            "cleanup_complete": True, "seq": 4, "events": events, "errors": [], "counts": {},
            "plan": {"spec_sha256": "example-hash", "spec": {"models": {
                "writer": {"backend": "generative", "model": "example"}}}},
            "provenance": {"synthetic_decisions": False, "spec_sha256": "example-hash",
                           "models": {"writer": {"mode": "live", "checkpoint_verified": False}}}}


def test_recording_preserves_exact_events_and_native_attestation(tmp_path):
    source = snapshot()
    original = deepcopy(source)
    entry = save_recording(tmp_path, source, capture_id="example", title="Example",
                           launch_pins={"writer": {"revision": "local-pin"}})
    raw = (tmp_path / entry["file"]).read_bytes()
    value = json.loads(raw)
    assert source == original == value["snapshot"]
    assert value["snapshot_sha256"] == hashlib.sha256(encoded(source)).hexdigest()
    assert entry["sha256"] == hashlib.sha256(raw).hexdigest()
    assert value["execution"] == "recorded" and not value["can_execute_edited_spec"]
    assert value["snapshot"]["provenance"]["models"]["writer"]["checkpoint_verified"] is False
    with pytest.raises(FileExistsError):
        save_recording(tmp_path, source, capture_id="example", title="Example")


@pytest.mark.parametrize("fault", ["fake", "cancelled", "dirty", "gap", "run", "timing", "error", "pin", "private"])
def test_recording_rejects_incomplete_or_misrepresented_capture(fault):
    source = snapshot()
    if fault == "fake": source["plan"]["spec"]["models"]["writer"]["backend"] = "fake"
    elif fault == "cancelled": source["status"] = "cancelled"
    elif fault == "dirty": source["cleanup_complete"] = False
    elif fault == "gap": source["events"][1]["seq"] = 3
    elif fault == "run": source["events"][1]["run_id"] = "other"
    elif fault == "timing": source["events"][1]["elapsed_s"] = 0.
    elif fault == "error": source["events"][1]["data"]["outcome"] = "error"
    elif fault == "pin": source["provenance"]["spec_sha256"] = "wrong"
    elif fault == "private": source["events"][1]["data"]["base_url"] = "private"
    with pytest.raises(ValueError):
        recording(source, capture_id="example", title="Example")


def test_recording_rejects_private_values_without_rewriting_events():
    source = snapshot()
    source["events"][1]["data"]["value"] = "http://loopback.example/v1"
    with pytest.raises(ValueError, match="private endpoint"):
        recording(source, capture_id="example", title="Example", forbidden_values=["http://loopback.example"])
