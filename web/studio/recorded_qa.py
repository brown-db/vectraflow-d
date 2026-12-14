"""Real-browser replay checks against the saved live captures; no model services."""

import asyncio
import json
import os
from pathlib import Path

from playwright.async_api import async_playwright

from qa import serve, validate

ROOT = Path(__file__).resolve().parents[2]
RECORDINGS = Path(os.environ.get("STUDIO_RECORDINGS_DIR", ROOT / "examples/recordings"))
OUTPUT = ROOT / ".verification/recorded-browser"


async def seek_end(page):
    await page.locator("#recording-seek").evaluate("input=>{input.value='1000';input.dispatchEvent(new Event('input'));}")
    await page.wait_for_function("document.querySelector('#run-status').textContent.includes('Replay complete')")


async def exported(page, path):
    await page.locator('[data-tab="report"]').click()
    async with page.expect_download() as download:
        await page.locator("#export").click()
    await (await download.value).save_as(str(path))
    return [json.loads(line) for line in path.read_text().splitlines()]


async def choose(page, entry):
    await page.locator("#recording").select_option(entry["capture_id"])
    await page.wait_for_function("id=>document.querySelector('#provenance').dataset.capture===id && document.querySelector('#recording').getAttribute('aria-busy')==='false'", arg=entry["capture_id"])
    assert await page.locator('#spec-version').text_content() == 'pipeline.v1 · JSON'
    assert 'Display uses current operator terminology' in await page.locator('#recording-note').text_content()


async def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not (RECORDINGS / "manifest.json").is_file():
        print(json.dumps({'status': 'skipped', 'reason': 'Private research recordings are not distributed. Supply STUDIO_RECORDINGS_DIR explicitly to check authorized local recordings.'}))
        return
    manifest = json.loads((RECORDINGS / "manifest.json").read_text())
    assert len(manifest["recordings"]) == 8
    checks, errors, requests = [], [], []
    async with serve() as (origin, manager, _):
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True, args=["--disable-dev-shm-usage", "--no-sandbox", "--renderer-process-limit=1"])
            try:
                page = await browser.new_page(viewport={"width": 1440, "height": 1080})
                page.set_default_timeout(15000)
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on("request", lambda request: requests.append((request.method, request.url)))
                await page.goto(origin)
                try:
                    await page.wait_for_function("document.documentElement.dataset.ready==='true'")
                except Exception:
                    await page.screenshot(path=str(OUTPUT / "startup-failure.png"), full_page=True)
                    print(json.dumps({"startup_errors": errors, "banner": await page.locator("#errors").inner_text()}), flush=True)
                    raise
                assert await page.locator("#recording option").count() == 9
                for entry in manifest["recordings"]:
                    await choose(page, entry)
                    await seek_end(page)
                    capture = json.loads((RECORDINGS / entry["file"]).read_text())
                    assert await exported(page, OUTPUT / (entry["capture_id"] + ".ndjson")) == capture["snapshot"]["events"]

                    from vectraflow.pipeline.migrate import convert_v1
                    from vectraflow.pipeline.spec import PipelineSpec
                    original_plan = capture['snapshot']['plan']
                    original_spec = original_plan['spec']
                    expected = convert_v1(original_spec)
                    # The browser download is an independent authoring draft, never a new recording.
                    async with page.expect_download() as pending:
                        await page.locator('#download-v2-config').click()
                    config_path = OUTPUT / (entry['capture_id'] + '.v2.json')
                    await (await pending.value).save_as(str(config_path))
                    assert json.loads(config_path.read_text()) == expected
                    PipelineSpec.model_validate_json(config_path.read_text())
                    assert json.loads(await page.locator('#report-plan').text_content()) == original_plan
                    assert 'Original JSON retains pipeline.v1 names' in await page.locator('#report-original-note').text_content()
                    # Display mappings must leave the immutable source object alone, and v2
                    # cts_* names must never be interpreted using the historical mapping.
                    parity = await page.evaluate("""async spec=>{
                      const {operatorDisplay,configurationV2}=await import('./display.js');
                      const before=JSON.stringify(spec);
                      const display=spec.steps.map(step=>operatorDisplay(spec,step));
                      const converted=configurationV2(spec);
                      return {display,converted,unchanged:before===JSON.stringify(spec),
                        current:converted.steps.map(step=>operatorDisplay(converted,step)),
                        unknown:operatorDisplay({schema_version:'pipeline.future'},{op:'cts_filter'})};
                    }""", original_spec)
                    assert parity['unchanged'] and parity['converted'] == expected
                    assert parity['unknown'] == {'op':'cts_filter'}
                    assert [s['op'] for s in parity['current']] == [s['op'] for s in expected['steps']]
                    for original, canonical in zip(original_plan['steps'], parity['display']):
                        node = page.locator(f'[data-node="{original["id"]}"]')
                        assert canonical['op'] in await node.inner_text()
                        assert canonical['label'] in await node.inner_text()
                        await node.click()
                        assert canonical['op'] in await page.locator('#inspector-title').text_content()
                        assert canonical['op'] in await page.locator('#node-details .node-title').text_content()
                    await page.locator('[data-tab="processing"]').click()
                    await page.locator('[data-inspect="events"]').click()
                    last_step = original_plan['steps'][-1]['id']
                    await page.locator(f'[data-node="{last_step}"]').click()
                    event = next(e for e in reversed(capture['snapshot']['events']) if e['step_id'] == last_step)
                    await page.locator(f'[data-event="{event["seq"]}"]').click()
                    assert json.loads(await page.locator('#detail-body pre').text_content()) == event
                    assert 'Original JSON retains pipeline.v1 names' in await page.locator('#detail-body').text_content()
                    await page.locator('#detail-close').click()

                    await page.locator('[data-tab="processing"]').click()
                    assert "Recorded live execution" in await page.locator("#execution-label").inner_text()
                    step_id = capture["snapshot"]["plan"]["steps"][-1]["id"]
                    await page.locator(f'[data-node="{step_id}"]').click()
                    assert set(await page.locator("#event-table [data-step]").evaluate_all("els=>els.map(e=>e.dataset.step)")) == {step_id}
                    await page.locator('[data-inspect="inputs"]').click()
                    assert await page.locator(".input-item").count() == entry["counts"]["arrivals"]
                    await page.locator('[data-inspect="events"]').click()
                    assert await page.locator("#spec").is_disabled()
                    assert await page.locator("#cancel").is_disabled()
                    assert await page.locator("#reconnect").is_disabled()
                checks.append("All eight saved pipelines replay through the shared inspector with exact NDJSON, source lineage and read-only controls")

                entry = next(e for e in manifest["recordings"] if e["capture_id"] == "w2e-groups")
                await choose(page, entry)
                await page.locator("#play-recording").click()
                await page.wait_for_function("parseFloat(document.querySelector('#recording-clock').textContent)>0.15")
                await page.locator("#play-recording").click()
                position = await page.locator("#recording-clock").inner_text()
                await page.wait_for_timeout(150)
                assert await page.locator("#recording-clock").inner_text() == position
                await page.locator("#recording-speed").select_option("4")
                await page.locator("#play-recording").click()
                await page.wait_for_function("text=>document.querySelector('#recording-clock').textContent!==text", arg=position)
                await page.locator("#play-recording").click()
                await page.locator("#recording-seek").evaluate("input=>{input.value='500';input.dispatchEvent(new Event('input'));}")
                capture = json.loads((RECORDINGS / entry["file"]).read_text())
                midpoint = capture["snapshot"]["events"][-1]["elapsed_s"] / 2
                expected = [e for e in capture["snapshot"]["events"] if e["elapsed_s"] <= midpoint]
                assert await exported(page, OUTPUT / "midpoint.ndjson") == expected
                await page.locator("#restart-recording").click()
                assert await page.locator("#export").is_disabled()
                await seek_end(page)
                assert await exported(page, OUTPUT / "repeated.ndjson") == capture["snapshot"]["events"]
                checks.append("Play/pause/speed/seek/restart preserve exact original event prefixes and timestamps")

                rejected = await page.evaluate("""async capture=>{
                  const {validateRecording,readRecording}=await import('./recorded.js');
                  const results=[];
                  for (const kind of ['sequence','identity','timing','synthetic']) {
                    const bad=structuredClone(capture);
                    if(kind==='sequence') bad.snapshot.events[1].seq=99;
                    if(kind==='identity') bad.snapshot.events[1].run_id='other';
                    if(kind==='timing') bad.snapshot.events[1].elapsed_s=-1;
                    if(kind==='synthetic') bad.snapshot.provenance.synthetic_decisions=true;
                    try {validateRecording(bad);results.push(false);} catch {results.push(true);}
                  }
                  try {await readRecording(new TextEncoder().encode(JSON.stringify(capture)), '0'.repeat(64));results.push(false);} catch {results.push(true);}
                  return results;
                }""", capture)
                assert rejected == [True] * 5
                checks.append("Invalid sequence/identity/timing, synthetic captures and checksum mismatches fail explicitly")

                await page.locator("#recording-file").set_input_files({"name": "invalid.json", "mimeType": "application/json", "buffer": b'{}'})
                await page.wait_for_function("!document.querySelector('#errors').hidden")
                assert await page.locator("#provenance").get_attribute("data-capture") == entry["capture_id"]
                await page.locator("#recording-file").set_input_files(RECORDINGS / "w2e-mide-join.json")
                await page.wait_for_function("document.querySelector('#provenance').dataset.capture==='w2e-mide-join'")
                await seek_end(page)
                assert await page.locator(".generic-output").count() == 8
                await page.locator(".generic-output summary").first.click()
                assert '"left"' in await page.locator(".generic-output").first.inner_text()
                assert '"right"' in await page.locator(".generic-output").first.inner_text()
                await page.screenshot(path=str(OUTPUT / "recorded-desktop.png"), full_page=True)
                await page.set_viewport_size({"width": 390, "height": 844})
                assert await page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
                await page.screenshot(path=str(OUTPUT / "recorded-mobile.png"), full_page=True)
                checks.append("Local-file import keeps valid playback on error and displays both-side join results on desktop/mobile")
                assert not any(method != "GET" for method, _ in requests), requests
                assert all(url.startswith(origin) for _, url in requests), requests
                assert manager.active is None
                checks.append("Native recording inspection performs only read requests and creates no execution run")
            finally:
                await browser.close()

    async with serve() as (url, manager, _), async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=["--disable-dev-shm-usage", "--no-sandbox", "--renderer-process-limit=1"])
        try:
            page = await browser.new_page(viewport={"width": 1440, "height": 1080})
            page.on("pageerror", lambda error: errors.append(str(error)))
            posted = []
            page.on("request", lambda request: posted.append(request.url) if request.method == "POST" else None)
            await page.goto(url)
            await page.wait_for_function("document.documentElement.dataset.ready==='true'")
            draft = await page.locator("#spec").input_value()
            await choose(page, manifest["recordings"][1])
            await seek_end(page)
            assert not posted and manager.active is None
            await page.locator("#return-editor").click()
            assert await page.locator("#spec").input_value() == draft
            assert await page.locator("#run").is_disabled()
            for entry in manifest["recordings"]:
                # Use the actual native file chooser, rather than assigning the
                # input directly or testing only the static replay application.
                async with page.expect_file_chooser() as picker:
                    await page.locator(".recording-import").click()
                await (await picker.value).set_files(RECORDINGS / entry["file"])
                await page.wait_for_function("id=>document.querySelector('#recording-feedback').dataset.state==='loaded' && document.querySelector('#provenance').dataset.capture===id && document.querySelector('#recording').getAttribute('aria-busy')==='false'", arg=entry["capture_id"])
                assert "Press Play" in await page.locator("#recording-feedback").inner_text()
                await seek_end(page)
                capture = json.loads((RECORDINGS / entry["file"]).read_text())
                assert await exported(page, OUTPUT / ("native-" + entry["capture_id"] + ".ndjson")) == capture["snapshot"]["events"]
            assert not posted and manager.active is None
            last_id = manifest["recordings"][-1]["capture_id"]
            async with page.expect_file_chooser() as picker:
                await page.locator(".recording-import").click()
            await (await picker.value).set_files(RECORDINGS / "manifest.json")
            await page.wait_for_function("document.querySelector('#recording-feedback').dataset.state==='error'")
            assert "Could not open manifest.json" in await page.locator("#recording-feedback").inner_text()
            assert await page.locator("#recording-feedback").is_visible()
            assert await page.locator("#provenance").get_attribute("data-capture") == last_id
            await page.locator("#return-editor").click()
            assert await page.locator("#spec").input_value() == draft
            assert await page.locator("#recording-feedback").inner_text() == ""
            checks.append("Native Studio file chooser opens all eight genuine captures with visible feedback and exact export; bad files retain the current recording and report the error beside the control")
            status, _ = await validate(page)
            assert status == 200
            async with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/api/runs")):
                await page.locator("#run").click()
            assert await page.locator("#recording").is_disabled()
            assert await page.locator("#recording-file").is_disabled()
            await page.locator("#cancel").click()
            await page.wait_for_function("document.querySelector('#run-status').textContent==='cancelled'")
            checks.append("Native Studio discovers recordings without inference, restores the editable draft and requires revalidation; active live runs cannot be replaced")
        finally:
            await browser.close()
    assert not errors, errors
    result = {"status": "passed", "checks": checks, "page_errors": errors, "recordings": len(manifest["recordings"])}
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(run())
