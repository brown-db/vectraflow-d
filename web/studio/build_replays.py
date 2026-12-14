"""Build the shared Studio replay viewer as a backend-free static website.

Only Python's standard library is required. Recordings remain fixed data assets;
the browser reuses PipelineStore and Studio's inspector/result/report views.
"""

import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]


def build(recordings, destination=None):
    recordings = Path(recordings)
    destination = Path(destination) if destination else ROOT / "web/studio/dist"
    manifest = json.loads((recordings / "manifest.json").read_text())
    if manifest.get("schema_version") != "pipeline.recordings.v1" or not manifest.get("recordings"):
        raise ValueError("expected a nonempty pipeline.recordings.v1 manifest")
    migration_spec = importlib.util.spec_from_file_location("authoring_migration", ROOT / "src/vectraflow/pipeline/migrate.py")
    migration = importlib.util.module_from_spec(migration_spec)
    migration_spec.loader.exec_module(migration)
    configurations = {}
    assets = {}
    identities = set()
    for entry in manifest["recordings"]:
        filename = entry["file"]
        if not isinstance(entry.get("capture_id"), str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,127}", entry["capture_id"]):
            raise ValueError("invalid recording identity")
        if Path(filename).name != filename or not filename.endswith(".json") or filename == "manifest.json":
            raise ValueError("recording filenames must be JSON files in the recording directory")
        if entry["capture_id"] in identities or filename in assets:
            raise ValueError("duplicate recording identity or filename")
        identities.add(entry["capture_id"])
        raw = (recordings / filename).read_bytes()
        if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("recording size/checksum mismatch")
        value = json.loads(raw)
        if (value.get("schema_version") != "pipeline.recording.v1" or value.get("execution") != "recorded" or
                value.get("original_execution") != "live" or value.get("can_execute_edited_spec") is not False or
                value.get("capture_id") != entry["capture_id"]):
            raise ValueError("expected a fixed recorded live execution")
        assets[filename] = raw
        original = value["snapshot"]["plan"]["spec"]
        configurations[entry["capture_id"] + ".v2.json"] = (
            migration.convert_v1_shape(original) if original["schema_version"] != "pipeline.v2" else original)
    destination.mkdir(parents=True, exist_ok=True)
    source = ROOT / "web/studio/src"
    for filename in ("index.html", "app.js", "store.js", "configuration.js", "forms.js", "transport.js", "recorded.js", "display.js", "studio.css"):
        text = (source / filename).read_text()
        text = text.replace("/shared/", "./shared/")
        if filename == "index.html":
            text = text.replace('<html lang="en">', '<html lang="en" data-replay-only="true">')
            text = text.replace('<p id="recording-note">', '<a id="watchlist-demo" href="./watchlist/" hidden>Original watchlist demo ↗</a><p id="recording-note">')
            text = text.replace('href="/"', 'href="./"').replace('href="/studio.css', 'href="./studio.css').replace('src="/app.js', 'src="./app.js')
        (destination / filename).write_text(text)
    shared = destination / "shared"
    (shared / "transports").mkdir(parents=True, exist_ok=True)
    for name in ("styles.css", "mark.svg", "state.js", "transports/api.js"):
        shutil.copyfile(ROOT / "web/shared" / name, shared / name)
    config_target = destination / "configurations"
    config_target.mkdir(exist_ok=True)
    for filename, spec in configurations.items():
        (config_target / filename).write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n")
    target = destination / "recordings"
    target.mkdir(exist_ok=True)
    for filename, raw in assets.items():
        (target / filename).write_bytes(raw)
    # Do not rewrite labels, timestamps, model outputs or hashes in the manifest.
    shutil.copyfile(recordings / "manifest.json", target / "manifest.json")
    hashes = {str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(destination.rglob("*")) if p.is_file() and p.name != "build-manifest.json"}
    (destination / "build-manifest.json").write_text(json.dumps({
        "schema_version": "pipeline.replay_site.v1", "recordings": len(assets),
        "inference_requests": 0, "files": hashes}, indent=2) + "\n")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(f"Recorded pipeline website ready: {build(args.recordings, args.output)}")


if __name__ == "__main__":
    main()
