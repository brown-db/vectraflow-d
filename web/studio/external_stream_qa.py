"""Browser authoring of a new typed chain over controlled HTTP arrivals."""
import asyncio
import json
from playwright.async_api import async_playwright, expect
from qa import serve, validate, completed
from tests.test_pipeline_sources import feed, spec_for
from tests.test_pipeline_contract import example


async def main():
    async with feed() as (url, _), serve() as (base, manager, _), async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=["--disable-dev-shm-usage", "--no-sandbox", "--renderer-process-limit=1"])
        page = await browser.new_page(viewport={'width': 1440, 'height': 1000})
        errors = []
        page.on('pageerror', lambda exc: errors.append(str(exc)))
        await page.goto(base)
        await page.wait_for_function("document.documentElement.dataset.ready==='true'")
        spec = spec_for(url)
        spec['steps'] = spec['steps'][:1]
        spec['steps'][0]['params']['threshold'] = 0.0
        await page.locator('[data-author="json"]').click()
        await page.locator('#spec').fill(json.dumps({**spec, 'source': example()['source']}))
        await page.locator('[data-author="form"]').click()
        await page.locator('[data-variant="source"]').select_option('rss')
        await page.locator('[data-field="source.url"]').fill(url)
        for key, value in [('poll_interval_s', '0.1'), ('max_records', '3'), ('max_duration_s', '3')]:
            await page.locator(f'[data-optional="source.{key}"]').check()
            await page.locator(f'[data-field="source.{key}"]').fill(value)
        await page.locator('[data-add="steps"]').click()
        await page.locator('[data-variant="steps.1"]').select_option('sem_topk')
        await page.locator('[data-variant="steps.1.params"]').select_option('landmark')
        await page.locator('[data-field="steps.1.params.questions.0.id"]').fill('news')
        await page.locator('[data-field="steps.1.params.questions.0.name"]').fill('News')
        await page.locator('[data-field="steps.1.params.questions.0.question"]').fill('Is this important news?')
        await page.locator('[data-field="steps.1.params.eligibility_threshold"]').fill('0')
        status, receipt = await validate(page)
        assert status == 200, receipt
        assert [s['op'] for s in receipt['plan']['steps']] == ['sem_filter', 'sem_topk']
        await page.locator('#run').click()
        await completed(page)
        run = manager.active
        assert run.snapshot()['counts']['arrivals'] == 3
        assert run.snapshot()['counts']['ranking_updates'] > 0
        assert 'RSS / Atom source' in await page.locator('#flow').inner_text()
        assert not errors, errors
        # Unbounded mode remains running during the quiet period and cancels cleanly.
        await page.locator('[data-tab="configure"]').click()
        spec = spec_for(url)
        spec['source'].update(max_records=None, max_duration_s=None, poll_interval_s=3600.0)
        await page.locator('[data-author="json"]').click()
        await page.locator('#spec').fill(json.dumps(spec))
        status, receipt = await validate(page)
        assert status == 200, receipt
        await page.locator('#run').click()
        await expect(page.locator('#execution-label')).to_contain_text('Continuous source')
        await page.locator('#cancel').click()
        await expect(page.locator('#run-status')).to_have_text('cancelled')
        assert not errors, errors
        # Scope is an explicit authoring choice. Changing it replaces the
        # variant fields and must not silently change the upstream port contract.
        await page.locator('[data-tab="configure"]').click()
        await page.locator('[data-author="json"]').click()
        await page.locator('#spec').fill(json.dumps(example('mide_windows')))
        await page.locator('[data-author="form"]').click()
        await page.locator('[data-variant="steps.1.params"]').select_option('landmark')
        assert await page.locator('[data-field="steps.1.params.questions.0.question"]').count() == 1
        assert await page.locator('[data-field="steps.1.params.question"]').count() == 0
        await page.locator('[data-variant="steps.1.params"]').select_option('closed_window')
        await page.locator('[data-field="steps.1.params.question"]').fill('Is this an important report?')
        status, receipt = await validate(page)
        assert status == 200, receipt
        assert receipt['plan']['steps'][1]['window_scope'] == 'closed_window'
        assert receipt['plan']['steps'][1]['publication'] == 'window_close'
        await page.locator('[data-node="important"]').click()
        await expect(page.locator('#node-details')).to_contain_text('Window scope')
        await expect(page.locator('#node-details')).to_contain_text('closed_window')
        assert not errors, errors
        await browser.close()
        print('PASS: form-assembled RSS/filter/top-k, validated plan, HTTP arrivals, live rankings, continuous state, cancellation, explicit top-k scope switching')


if __name__ == '__main__':
    asyncio.run(main())
