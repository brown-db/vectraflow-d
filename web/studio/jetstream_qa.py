"""Jetstream form authoring, actual socket arrivals, output and cancellation."""
import asyncio
import json
from pathlib import Path
from playwright.async_api import async_playwright, expect
from qa import serve, validate, completed
from tests.test_pipeline_jetstream import socket_feed
from tests.test_pipeline_sources import settings


async def main():
    async with socket_feed() as (url, paths, _, _), socket_feed('quiet') as (quiet_url, _, _, closed), serve(settings()) as (base, manager, _), async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=['--disable-dev-shm-usage', '--no-sandbox', '--renderer-process-limit=1'])
        page = await browser.new_page(viewport={'width': 1440, 'height': 1000})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        try:
            await page.goto(base)
            await page.wait_for_function("document.documentElement.dataset.ready==='true'")
            await page.locator('#example').select_option('bluesky_posts')
            # Transport changes use the same schema-driven source selector.
            await page.locator('[data-variant="source"]').select_option('rss')
            await page.locator('[data-variant="source"]').select_option('jetstream')
            await page.locator('[data-optional="source.url"]').check()
            await page.locator('[data-field="source.url"]').fill(url)
            for key, value in [('max_records', '3'), ('max_duration_s', '5'), ('buffer_frames', '1')]:
                await page.locator(f'[data-optional="source.{key}"]').check()
                await page.locator(f'[data-field="source.{key}"]').fill(value)
            # Aggressive tails must preserve cumulative results and cursor details.
            await page.locator('[data-author="json"]').click()
            draft=json.loads(await page.locator('#spec').input_value())
            draft['history']=dict(server_events=3,browser_events=2)
            await page.locator('#spec').fill(json.dumps(draft))
            status, receipt = await validate(page)
            assert status == 200, receipt
            assert receipt['plan']['runtime_nodes'][0]['record_source'] == 'JetstreamRecords'
            assert await page.locator('.flow-node').evaluate_all('nodes=>nodes.map(node=>node.dataset.node)') == ['posts', 'post_filter', 'post_watch', 'results']
            await page.locator('#run').click()
            await completed(page)
            snapshot = manager.active.snapshot()
            assert snapshot['counts']['arrivals'] == 3 and snapshot['counts']['decisions'] == 5
            assert snapshot['counts']['ranking_updates'] == 2 and snapshot['cleanup_complete']
            assert len(paths) == 2
            assert snapshot['history']['truncated'] and len(snapshot['events'])==3
            assert snapshot['sources']['posts']['websocket']['cursor']==6
            await expect(page.locator('#source-note')).to_contain_text('Live WebSocket')
            await expect(page.locator('#source-note')).to_contain_text('Resume cursor: 6')
            await expect(page.locator('#source-note')).to_contain_text('Ignored updates: 1; deletes: 1')
            assert 'Newest' in await page.locator('#results').inner_text()
            Path('docs/screenshots').mkdir(parents=True, exist_ok=True)
            await page.screenshot(path='docs/screenshots/studio-jetstream.png', full_page=True)
            spec = json.loads(await page.locator('#spec').input_value())
            spec['source'].update(url=quiet_url, max_records=None, max_duration_s=None)
            await page.locator('[data-tab="configure"]').click()
            await page.locator('[data-author="json"]').click()
            await page.locator('#spec').fill(json.dumps(spec))
            status, receipt = await validate(page)
            assert status == 200, receipt
            await page.locator('#run').click()
            await expect(page.locator('#execution-label')).to_contain_text('Continuous source')
            await expect(page.locator('#source-note')).to_contain_text('connected')
            await page.locator('#cancel').click()
            await expect(page.locator('#run-status')).to_have_text('cancelled')
            await asyncio.wait_for(closed.wait(), 5)
            assert manager.active.materialized.nodes['posts'].records.socket is None
            assert not errors, errors
            print(json.dumps({'status': 'passed', 'checks': ['Jetstream source forms and authoritative plan', 'WebSocket reconnect, cursor and 3 actual post arrivals', 'filter membership, incremental top-k and live output', 'visible update/delete policy', 'quiet continuous connection and cancellation cleanup'], 'page_errors': errors}))
        finally:
            await browser.close()


if __name__ == '__main__':
    asyncio.run(main())
