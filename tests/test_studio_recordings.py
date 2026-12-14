"""Read-only recording discovery and assets never allocate an execution run."""

import json

import httpx
import pytest

from vectraflow.pipeline.api import create_app
from vectraflow.watchlist.engine import Settings


@pytest.mark.asyncio
async def test_recording_catalog_and_files_are_read_only(tmp_path):
    entry = {"capture_id": "example", "file": "example.json", "title": "Example", "sha256": "example", "bytes": 2}
    manifest = {"schema_version": "pipeline.recordings.v1", "recordings": [entry]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "example.json").write_text("{}")
    app = create_app(Settings(), recordings_dir=tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/api/recordings")).json() == manifest
        assert (await client.get("/recordings/example.json")).json() == {}
        assert (await client.post("/recordings/example.json", json={})).status_code == 405
        assert app.state.manager.active is None and not app.state.manager.runs


@pytest.mark.asyncio
async def test_missing_recordings_leave_studio_available(tmp_path):
    app = create_app(Settings(), recordings_dir=tmp_path / "missing")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/api/recordings")).json() == {"schema_version": "pipeline.recordings.v1", "recordings": []}
        assert (await client.get("/api/examples")).status_code == 200
        assert (await client.get("/api/schema")).status_code == 200


@pytest.mark.asyncio
async def test_invalid_recording_manifest_has_a_static_error(tmp_path):
    (tmp_path / "manifest.json").write_text("invalid JSON")
    app = create_app(Settings(), recordings_dir=tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/recordings")
        assert response.status_code == 500 and response.json()["detail"] == "recording_manifest_unavailable"


@pytest.mark.asyncio
async def test_studio_assets_refresh_together_after_checkout_updates(tmp_path):
    app = create_app(Settings(), recordings_dir=tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        html = await client.get("/")
        assert '/app.js?v=' in html.text and '/studio.css?v=' in html.text
        for path in ["/", "/app.js", "/studio.css", "/recorded.js", "/api/recordings"]:
            response = await client.get(path)
            assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
