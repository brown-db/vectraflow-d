"""Reference retrieval browser contract with deterministic HTTP fixtures."""

import asyncio
import json
import os
from pathlib import Path

from playwright.async_api import async_playwright

from qa import serve, validate, click_tab, completed
from tests.test_pipeline_retrieval import spec_fixture, settings

ROOT = Path(__file__).resolve().parents[2]


async def run():
    spec = spec_fixture()
    fault = {"enabled": False}
    cfg, generation, calls, writers, decisions = settings(spec)
    factory = cfg.generative_client_factory
    async def controlled_factory(profile):
        provider = await factory(profile)
        complete = provider.complete_batch
        async def output(*args, **kwargs):
            if fault["enabled"]:
                return [[json.dumps({"template": "Question without required placeholders"})]]
            return await complete(*args, **kwargs)
        provider.complete_batch = output
        return provider
    cfg.generative_client_factory = controlled_factory
    checks, errors = [], []
    async with serve(cfg) as (url, manager, _), async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=["--disable-dev-shm-usage", "--no-sandbox", "--renderer-process-limit=1"])
        page = await browser.new_page(viewport={"width": 1440, "height": 1080})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(15000)
        try:
            await page.goto(url)
            await page.wait_for_function("document.documentElement.dataset.ready==='true'")
            await page.locator("#example").select_option("w2e_retrieval")
            assert await page.locator('[data-field="steps.0.params.threshold"]').input_value()
            await page.locator('[data-author="json"]').click()
            await page.locator("#spec").fill(json.dumps(spec, indent=2))
            status, receipt = await validate(page)
            assert status == 200 and receipt["can_run"]
            await page.locator('[data-node="route"]').click()
            assert "CtsJevFilterOp" in await page.locator("#node-details").inner_text()
            assert "Reference relation" in await page.locator("#node-details").inner_text()
            await page.locator('[data-node="rank"]').click()
            assert "stories + rank" in await page.locator("#node-details").inner_text()
            checks.append("Selectable retrieval preset and schema forms resolve reference router and shared window/ranking bindings")
            async with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/api/runs")) as created:
                await page.locator("#run").click()
            run_id = (await (await created.value).json())["run_id"]
            await completed(page)
            await manager.runs[run_id].task
            snapshot = manager.runs[run_id].snapshot()
            assert snapshot["status"] == "completed" and snapshot["counts"]["windows"] == 2
            assert len(generation) == 1 and not snapshot["errors"]
            assert await page.locator(".generic-output").count() == 2
            await page.locator(".generic-output summary").first.click()
            assert '"rankings"' in await page.locator(".generic-output").first.inner_text()
            assert '"entity_id": "cuba"' in await page.locator(".generic-output").first.inner_text()
            await page.locator('[data-node="route"]').click()
            assert set(await page.locator("#event-table [data-step]").evaluate_all("els=>els.map(e=>e.dataset.step)")) == {"route"}
            assert "reference_change" in await page.locator("#event-table").inner_text()
            await page.locator("#event-table [data-event]").filter(has_text="reference_routes").first.click()
            assert '"input_ids"' in await page.locator("#detail-body").inner_text()
            await page.keyboard.press("Escape")
            await page.locator('[data-inspect="inputs"]').click()
            assert await page.locator(".input-item").count() == 6
            await page.locator('[data-inspect="events"]').click()
            shots = ROOT / "docs/screenshots"
            shots.mkdir(parents=True, exist_ok=True)
            await page.screenshot(path=str(shots / "studio-retrieval-desktop.png"), full_page=True)
            checks.append("Maintained reference routes and per-window rankings preserve entity identities and source lineage in the generic inspector")

            projected = await page.evaluate("""async snap=>{
              const {PipelineStore}=await import('./store.js');return new PipelineStore(snap).project();
            }""", snapshot)
            assert projected["counts"] == snapshot["counts"]
            assert projected["errors"] == snapshot["errors"]
            await click_tab(page, "report")
            assert "reference_routes" in await page.locator("#report-steps").inner_text()
            checks.append("Browser projection matches server window counts and per-step retrieval report")

            fault["enabled"] = True
            async with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/api/runs")) as failed:
                await page.locator("#run").click()
            failed_id = (await (await failed.value).json())["run_id"]
            await page.wait_for_function("document.querySelector('#run-status').textContent==='failed'", timeout=20000)
            await manager.runs[failed_id].task
            failure = manager.runs[failed_id].snapshot()
            assert failure["counts"]["inference_errors"] == 1 and failure["counts"]["windows"] == 0
            assert await page.locator("#errors").is_visible()
            await page.locator('[data-node="route"]').click()
            assert "reference_template_failed" in await page.locator("#event-table").inner_text()
            assert not [e for e in failure["events"] if e["type"] == "output"]
            assert all(c._http_client.is_closed for c in writers + decisions)
            checks.append("Invalid generated template fails visibly before any article or routing output")
            assert not errors, errors
            result = {"status": "passed", "checks": checks, "page_errors": errors,
                      "inference": "fixture HTTP generation and decisions; real maintained filters, windows and per-prompt heaps"}
            destination = ROOT / ".verification"
            destination.mkdir(parents=True, exist_ok=True)
            (destination / f"retrieval-browser-{os.environ.get('SLURM_JOB_ID', 'local')}.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result, indent=2), flush=True)
        finally:
            await browser.close()


if __name__ == "__main__":
    asyncio.run(run())
