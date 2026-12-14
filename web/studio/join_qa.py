"""Finite semantic join browser contract with fixture HTTP embeddings."""

import asyncio
import json
import os
from pathlib import Path

from playwright.async_api import async_playwright

from qa import serve, validate, click_tab, completed
from tests.test_pipeline_join import spec_fixture, settings

ROOT = Path(__file__).resolve().parents[2]


async def run():
    spec = spec_fixture()
    fault = {"enabled": False}
    cfg, calls, clients = settings(spec)
    factory=cfg.embedding_client_factory
    async def controlled_factory(profile):
        provider=await factory(profile)
        encode=provider.get_embeddings
        async def generate(texts):
            if fault["enabled"]: raise ValueError("fixture embedding failure")
            return await encode(texts)
        provider.get_embeddings=generate
        return provider
    cfg.embedding_client_factory=controlled_factory
    checks, errors = [], []
    async with serve(cfg) as (url, manager, _), async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=["--disable-dev-shm-usage", "--no-sandbox", "--renderer-process-limit=1"])
        page = await browser.new_page(viewport={"width": 1440, "height": 1080})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(15000)
        try:
            await page.goto(url)
            await page.wait_for_function("document.documentElement.dataset.ready==='true'")
            await page.locator("#example").select_option("w2e_mide_join")
            assert await page.locator('[data-field="steps.0.params.similarity_threshold"]').input_value()
            await page.locator('[data-author="json"]').click()
            await page.locator("#spec").fill(json.dumps(spec, indent=2))
            status, receipt = await validate(page)
            assert status == 200 and receipt["can_run"]
            await page.locator('[data-node="related"]').click()
            assert "EmbeddingBatchJoinImpl" in await page.locator("#node-details").inner_text()
            assert await page.locator('[data-node="news"]').count()==1
            assert await page.locator('[data-node="posts"]').count()==1
            assert await page.locator('[data-node="related"]').count()==1
            assert await page.locator('.flow-combine').count()==1
            checks.append("Selectable join preset and forms resolve the authoritative two-source graph")
            async with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/api/runs")) as created:
                await page.locator("#run").click()
            run_id = (await (await created.value).json())["run_id"]
            await completed(page)
            await manager.runs[run_id].task
            snapshot = manager.runs[run_id].snapshot()
            assert snapshot["status"] == "completed" and snapshot["counts"]["windows"] == 0
            assert len(calls) == 2 and not snapshot["errors"]
            assert await page.locator(".generic-output").count() == 3
            await page.locator(".generic-output summary").first.click()
            assert '"left"' in await page.locator(".generic-output").first.inner_text()
            assert '"right"' in await page.locator(".generic-output").first.inner_text()
            await page.locator('[data-node="related"]').click()
            assert set(await page.locator("#event-table [data-step]").evaluate_all("els=>els.map(e=>e.dataset.step)")) == {"related"}
            await page.locator("#event-table [data-event]").filter(has_text="join_result").first.click()
            assert '"input_ids"' in await page.locator("#detail-body").inner_text()
            await page.keyboard.press("Escape")
            await page.locator('[data-inspect="inputs"]').click()
            assert await page.locator(".input-item").count() == 6
            await page.locator('[data-inspect="events"]').click()
            shots = ROOT / "docs/screenshots"
            shots.mkdir(parents=True, exist_ok=True)
            await page.screenshot(path=str(shots / "studio-join-desktop.png"), full_page=True)
            checks.append("Maintained embedding join displays collision-safe left/right records with complete pair lineage")

            projected = await page.evaluate("""async snap=>{
              const {PipelineStore}=await import('./store.js');return new PipelineStore(snap).project();
            }""", snapshot)
            assert projected["counts"] == snapshot["counts"]
            assert projected["errors"] == snapshot["errors"]
            await click_tab(page, "report")
            assert "join_result" in await page.locator("#report-steps").inner_text()
            checks.append("Browser projection matches server counts, both source steps and join report")

            fault["enabled"] = True
            async with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/api/runs")) as failed:
                await page.locator("#run").click()
            failed_id = (await (await failed.value).json())["run_id"]
            await page.wait_for_function("document.querySelector('#run-status').textContent==='failed'", timeout=20000)
            await manager.runs[failed_id].task
            failure = manager.runs[failed_id].snapshot()
            assert failure["counts"]["inference_errors"] == 1 and failure["counts"]["windows"] == 0
            assert await page.locator("#errors").is_visible()
            await page.locator('[data-node="related"]').click()
            assert "join_failed" in await page.locator("#event-table").inner_text()
            assert not [e for e in failure["events"] if e["type"] == "output"]
            assert all(c._http_client.is_closed for c in clients)
            checks.append("Embedding failure is visible without fabricated pairs or a successful empty join")
            assert not errors, errors
            result = {"status": "passed", "checks": checks, "page_errors": errors,
                      "inference": "fixture HTTP embeddings; real maintained BatchJoinOp and EmbeddingBatchJoinImpl"}
            destination = ROOT / ".verification"
            destination.mkdir(parents=True, exist_ok=True)
            (destination / f"join-browser-{os.environ.get('SLURM_JOB_ID', 'local')}.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result, indent=2), flush=True)
        finally:
            await browser.close()


if __name__ == "__main__":
    asyncio.run(run())
