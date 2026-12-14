"""Studio feedback: authoring layout, new drafts, feed history and event bursts."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from playwright.async_api import async_playwright, expect
from qa import serve, validate, completed
from tests.test_pipeline_sources import rss, spec_for


@asynccontextmanager
async def large_feed():
    body = rss([(str(index), f'Article {index}') for index in range(600)])
    async def respond(reader, writer):
        try:
            await reader.readuntil(b'\r\n\r\n')
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: ' + str(len(body)).encode() + b'\r\nConnection: close\r\n\r\n' + body)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()
    server = await asyncio.start_server(respond, '127.0.0.1', 0)
    try:
        yield f'http://127.0.0.1:{server.sockets[0].getsockname()[1]}/feed'
    finally:
        server.close()
        await server.wait_closed()


async def main():
    async with large_feed() as feed_url, serve() as (base, manager, _), async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=['--disable-dev-shm-usage', '--no-sandbox', '--renderer-process-limit=1'])
        page = await browser.new_page(viewport={'width': 1440, 'height': 1000})
        page.set_default_timeout(15000)
        Path('docs/screenshots').mkdir(parents=True, exist_ok=True)
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        try:
            await page.goto(base)
            await page.wait_for_function("document.documentElement.dataset.ready==='true'")
            await page.locator('[data-field="steps.0.params.k"]').fill('2')
            await expect(page.locator('#example')).to_have_value('__new__')
            await expect(page.locator('#example option:checked')).to_have_text('New template · unsaved')
            await page.locator('[data-add="steps.0.params.questions"]').click()
            await expect(page.locator('[data-path="steps.0.params.questions.1"] > legend')).to_have_text('Question 2')
            original = await page.evaluate("async()=> (await (await fetch('/api/examples')).json())[0].spec")
            await page.locator('#example').select_option('w2e_watchlist')
            assert json.loads(await page.locator('#spec').input_value()) == original
            await page.locator('#example').select_option('__new__')
            assert json.loads(await page.locator('#spec').input_value())['steps'] == []
            assert await page.locator('[data-add="steps"]').is_visible()
            status, _ = await validate(page)
            assert status == 422  # blank authoring state is never silently executable
            await page.locator('[data-add="steps"]').click()
            assert len(json.loads(await page.locator('#spec').input_value())['steps']) == 1

            await page.locator('#example').select_option('rss_news')
            steps = json.loads(await page.locator('#spec').input_value())['steps']
            card = page.locator('.operator-card').first
            await card.get_by_role('button', name='Move down', exact=True).click()
            moved = json.loads(await page.locator('#spec').input_value())['steps']
            assert [step['id'] for step in moved] == [step['id'] for step in reversed(steps)]
            status, _ = await validate(page)
            assert status == 422
            await page.locator('.operator-card').nth(1).get_by_role('button', name='Move up', exact=True).click()
            status, _ = await validate(page)
            assert status == 200
            await page.screenshot(path=str(Path('docs/screenshots/studio-usability-desktop.png')), full_page=True)
            await page.locator('[data-field="steps.0.params.question"]').focus()
            await page.screenshot(path=str(Path('docs/screenshots/studio-focus-desktop.png')), full_page=True)
            await page.set_viewport_size({'width': 390, 'height': 844})
            await page.locator('.operator-card > legend').first.scroll_into_view_if_needed()
            assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            layout = await page.locator('.operator-toolbar').first.evaluate("""node=>Array.from(node.children).map(button=>{
              const r=button.getBoundingClientRect();return {x:r.x,y:r.y,right:r.right,bottom:r.bottom,height:r.height};})""")
            assert all(rect['height'] >= 36 for rect in layout)
            for index, a in enumerate(layout):
                for b in layout[index+1:]:
                    assert a['right'] <= b['x'] or b['right'] <= a['x'] or a['bottom'] <= b['y'] or b['bottom'] <= a['y']
            await page.screenshot(path=str(Path('docs/screenshots/studio-usability-mobile.png')), full_page=True)
            await page.locator('[data-field="steps.0.params.question"]').focus()
            await page.screenshot(path=str(Path('docs/screenshots/studio-focus-mobile.png')), full_page=True)
            await page.set_viewport_size({'width': 1440, 'height': 1000})

            # Real server/operator run, with more than 3,000 actual emitted events.
            spec = spec_for(feed_url)
            spec['history'] = dict(server_events=10000, browser_events=10000)
            spec['source'].update(initial_max_records=600, max_records=600, max_duration_s=30.0)
            spec['steps'][0]['params']['threshold'] = 0.0
            spec['steps'][1]['params']['eligibility_threshold'] = 0.0
            await page.locator('[data-author="json"]').click()
            await page.locator('#spec').fill(json.dumps(spec))
            status, _ = await validate(page)
            assert status == 200
            await page.evaluate("""async()=>{
              const {PipelineStore}=await import('./store.js');
              const project=PipelineStore.prototype.project;window.projectCalls=0;
              PipelineStore.prototype.project=function(){window.projectCalls++;return project.call(this);};
            }""")
            await page.locator('#run').click()
            await completed(page)
            snapshot = manager.active.snapshot()
            assert snapshot['counts']['arrivals'] == 600
            assert snapshot['seq'] > 3000
            assert await page.locator('#input-list .input-item').count() == 0
            await page.locator('[data-node="cuba_filter"]').click()
            assert await page.locator('#event-table [data-event]').count() == 200
            assert '600 total arrivals' in await page.locator('#event-count').inner_text()
            assert await page.evaluate('window.projectCalls') < snapshot['seq'] // 5
            assert 'selected 600 of 600' in await page.locator('#source-note').inner_text()
            await page.locator('[data-inspect="inputs"]').click()
            assert await page.locator('.input-item').count() == 200
            assert 'latest 200 of 600' in await page.locator('#input-list').inner_text()
            await page.locator('[data-tab="report"]').click()
            async with page.expect_download() as download:
                await page.locator('#export').click()
            lines = Path(await (await download.value).path()).read_text().splitlines()
            assert len(lines) == snapshot['seq']  # no event loss from batching/display limits
            # Use a genuine saved capture when the local verification assets
            # are available; never relabel the fake RSS run as live playback.
            recorded_return = False
            saved = Path(__file__).resolve().parents[2] / 'examples/recordings/w2e-filter.json'
            if saved.is_file():
                draft = await page.locator('#spec').input_value()
                await page.locator('#recording-file').set_input_files(str(saved))
                await expect(page.locator('#return-editor')).to_be_visible()
                await page.locator('#return-editor').click()
                await expect(page.locator('#run-status')).to_have_text('No run')
                assert await page.locator('#spec').input_value() == draft
                recorded_return = True
            assert not errors, errors
            print(json.dumps({'status': 'passed', 'checks': ['new template and immutable examples', 'empty draft/add operator', 'Question 2 label', 'operator reorder/validation and mobile layout', '600 RSS arrivals and >3000 events with batched rendering', 'bounded input DOM and full trace export'], 'events': snapshot['seq'], 'projection_calls': await page.evaluate('window.projectCalls'), 'recording_return': recorded_return, 'page_errors': errors}))
        finally:
            await browser.close()


if __name__ == '__main__':
    asyncio.run(main())
