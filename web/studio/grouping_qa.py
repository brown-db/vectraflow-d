"""Dynamic grouping browser contract with fixture HTTP generation."""

import asyncio
import json
import os
from pathlib import Path

from playwright.async_api import async_playwright

from qa import serve, validate, click_tab, completed
from tests.test_pipeline_group_by import spec_fixture, settings

ROOT = Path(__file__).resolve().parents[2]


async def run():
    spec = spec_fixture()
    fault = {"enabled": False}
    cfg, calls, clients = settings(spec, output=lambda body: {
        "group_name": None if fault["enabled"] else "Fixture topic",
        "group_description": "Synthetic fixture; no semantic inference."})
    checks, errors = [], []
    async with serve(cfg) as (url, manager, _), async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=["--disable-dev-shm-usage", "--no-sandbox", "--renderer-process-limit=1"])
        page = await browser.new_page(viewport={"width": 1440, "height": 1080})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(15000)
        try:
            await page.goto(url)
            await page.wait_for_function("document.documentElement.dataset.ready==='true'")
            await page.locator("#example").select_option("w2e_groups")
            assert await page.locator('[data-field="steps.0.params.instruction"]').input_value()
            await page.locator('[data-author="json"]').click()
            await page.locator("#spec").fill(json.dumps(spec, indent=2))
            status, receipt = await validate(page)
            assert status == 200 and receipt["can_run"]
            await page.locator('[data-node="topics"]').click()
            assert "DynamicLLMGroupByImpl" in await page.locator("#node-details").inner_text()
            checks.append("Selectable grouping preset and schema forms resolve maintained assignment binding")
            async with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/api/runs")) as created:
                await page.locator("#run").click()
            run_id = (await (await created.value).json())["run_id"]
            await completed(page)
            await manager.runs[run_id].task
            snapshot = manager.runs[run_id].snapshot()
            assert snapshot["status"] == "completed" and snapshot["counts"]["windows"] == 0
            assert len(calls) == 6 and not snapshot["errors"]
            assert await page.locator(".generic-output").count() == 6
            await page.locator(".generic-output summary").first.click()
            assert '"group_id"' in await page.locator(".generic-output").first.inner_text()
            assert '"group_name": "Fixture topic"' in await page.locator(".generic-output").first.inner_text()
            await page.locator('[data-node="topics"]').click()
            assert set(await page.locator("#event-table [data-step]").evaluate_all("els=>els.map(e=>e.dataset.step)")) == {"topics"}
            await page.locator("#event-table [data-event]").filter(has_text="group_assignment").first.click()
            assert '"input_ids"' in await page.locator("#detail-body").inner_text()
            await page.keyboard.press("Escape")
            await page.locator('[data-inspect="inputs"]').click()
            assert await page.locator(".input-item").count() == 6
            await page.locator('[data-inspect="events"]').click()
            shots = ROOT / "docs/screenshots"
            shots.mkdir(parents=True, exist_ok=True)
            await page.screenshot(path=str(shots / "studio-grouping-desktop.png"), full_page=True)
            checks.append("Maintained assignment emits labeled records with stable group identities and source lineage in the generic inspector")

            projected = await page.evaluate("""async snap=>{
              const {PipelineStore}=await import('./store.js');return new PipelineStore(snap).project();
            }""", snapshot)
            assert projected["counts"] == snapshot["counts"]
            assert projected["errors"] == snapshot["errors"]
            await click_tab(page, "report")
            assert "group_assignment" in await page.locator("#report-steps").inner_text()
            checks.append("Browser projection matches server counts and per-step grouping report")

            fault["enabled"] = True
            async with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/api/runs")) as failed:
                await page.locator("#run").click()
            failed_id = (await (await failed.value).json())["run_id"]
            await page.wait_for_function("document.querySelector('#run-status').textContent==='failed'", timeout=20000)
            await manager.runs[failed_id].task
            failure = manager.runs[failed_id].snapshot()
            assert failure["counts"]["inference_errors"] == 1 and failure["counts"]["windows"] == 0
            assert await page.locator("#errors").is_visible()
            await page.locator('[data-node="topics"]').click()
            assert "group_assignment_failed" in await page.locator("#event-table").inner_text()
            assert not [e for e in failure["events"] if e["type"] == "output"]
            assert all(c._http_client.is_closed for c in clients)
            checks.append("Invalid generated group remains observable without a fabricated assignment")
            assert not errors, errors
            result = {"status": "passed", "checks": checks, "page_errors": errors,
                      "inference": "fixture HTTP generation; real maintained dynamic grouping execution"}
            destination = ROOT / ".verification"
            destination.mkdir(parents=True, exist_ok=True)
            (destination / f"grouping-browser-{os.environ.get('SLURM_JOB_ID', 'local')}.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result, indent=2), flush=True)
        finally:
            await browser.close()


if __name__ == "__main__":
    asyncio.run(run())
