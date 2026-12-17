"""Static build and real-browser acceptance. Run on a compute node on Oscar."""
import asyncio
from contextlib import contextmanager
from functools import partial
import hashlib
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from threading import Thread
from urllib.parse import unquote, urlsplit

from playwright.async_api import async_playwright, expect
from build import build, ROOT, SITE

OUTPUT = ROOT / '.verification/public-site-qa'


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.stylesheets = []
    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == 'link' and values.get('rel') == 'stylesheet':
            self.stylesheets.append(values['href'])
        for key in ('href', 'src'):
            if key in values:
                self.links.append((tag, values[key]))


def check_build():
    destination = build()
    first = (destination / 'build-manifest.json').read_bytes()
    # Removed or obsolete files must not survive another build.
    (destination / 'obsolete-private-file.txt').write_text('stale')
    (destination / 'news').mkdir()
    (destination / 'news/recording.json').write_text('stale third-party text')
    build()
    assert not (destination / 'obsolete-private-file.txt').exists()
    assert (destination / 'build-manifest.json').read_bytes() == first
    manifest = json.loads(first)
    for name, expected in manifest['files'].items():
        assert hashlib.sha256((destination / name).read_bytes()).hexdigest() == expected, name
    assert set(manifest['files']) == {str(p.relative_to(destination)) for p in destination.rglob('*') if p.is_file() and p.name != 'build-manifest.json'}
    from vectraflow.pipeline.migrate import convert_v1
    from vectraflow.pipeline.spec import PipelineSpec
    for path in ('news', 'examples', 'assets/examples.json', 'get-started/w2e_filter.json'):
        assert not (destination / path).exists(), path
    assert not list(destination.rglob('*w2e*'))
    assert not list(destination.rglob('*mide*'))
    assert 'recordings' not in manifest
    assert (destination / 'arxiv/pipeline.json').read_bytes() == (ROOT / 'docs/evidence/arxiv_soak/pipeline.json').read_bytes()
    arxiv_v2 = json.loads((destination / 'arxiv/pipeline.v2.json').read_text())
    assert arxiv_v2 == convert_v1(json.loads((destination / 'arxiv/pipeline.json').read_text()))
    PipelineSpec.model_validate(arxiv_v2)
    assert not (destination / 'docs').exists()
    assert not list(destination.rglob('*.md'))
    for page in destination.rglob('*.html'):
        parser = Links()
        parser.feed(page.read_text())
        if manifest['publication'].get('unlisted'):
            assert '<meta name="robots" content="noindex, nofollow">' in page.read_text(), page
        if page.relative_to(destination).as_posix() == 'about/index.html':
            assert 'url=../data/' in page.read_text()
            continue
        assert len(parser.stylesheets) == 1, (page, parser.stylesheets)
        assert '@import' not in (page.parent / parser.stylesheets[0]).read_text()
        for tag, url in parser.links:
            parsed = urlsplit(url)
            if parsed.scheme or not parsed.path:
                continue
            assert not parsed.path.startswith('/'), (page, url)
            target = page.parent / unquote(parsed.path)
            assert target.exists(), (page, url)
    return destination


@contextmanager
def server(directory):
    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass
        def copyfile(self, source, outputfile):
            try:
                super().copyfile(source, outputfile)
            except (BrokenPipeError, ConnectionResetError):
                # Navigating away can cancel a static fetch already in flight.
                pass
    http = ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, directory=str(directory)))
    thread = Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{http.server_port}'
    finally:
        http.shutdown()
        thread.join(timeout=5)
        http.server_close()


async def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'summary.json').write_text(json.dumps({'status': 'running'}) + '\n')
    destination = check_build()
    checks = ['Deterministic builds, stale asset removal, hashes, local links and excluded W2E/MiDe downloads',
              'Original arXiv evidence and pipeline.v2 configuration preserved']
    errors, bad_requests, bad_responses = [], [], []
    with tempfile.TemporaryDirectory(prefix='pages-', dir=OUTPUT) as staging, server(staging) as origin:
        shutil.copytree(destination, Path(staging) / 'vectraflow-d')
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True, args=['--disable-dev-shm-usage', '--no-sandbox', '--renderer-process-limit=1'])
            context = await browser.new_context(viewport={'width':1440, 'height':1000})
            base = origin + '/vectraflow-d/'
            async def route(request_route):
                request = request_route.request
                if not request.url.startswith(base) or request.method != 'GET' or '/api/' in request.url:
                    bad_requests.append(request.url)
                    await request_route.abort()
                else:
                    await request_route.continue_()
            await context.route('**/*', route)
            page = await context.new_page()
            page.set_default_timeout(15000)
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.on('response', lambda response: bad_responses.append((response.status,response.url)) if response.status >= 400 else None)
            try:
                await page.goto(base)
                assert await page.locator('.hero .authors li').count() == 4
                links = await page.locator('.hero .resource-links a').evaluate_all('(links)=>links.map(a=>a.href)')
                assert len(links) == 4
                assert sum(url.startswith('https://') for url in links) == 4
                assert 'https://arxiv.org/abs/2612.25349' in links
                assert await page.locator('#research, section#authors, .pending').count() == 0
                assert 'Recorded demonstrations' not in await page.locator('body').inner_text()
                await page.get_by_role('link', name='Data sources', exact=True).click()
                assert await page.locator('h1').inner_text() == 'Data sources'
                assert await page.get_by_role('link', name='arXiv metadata terms', exact=True).count() == 1
                await page.goto(base + 'about/')
                await page.wait_for_url(base + 'data/')
                await page.get_by_role('link', name='Get started', exact=True).click()
                setup = await page.locator('main').inner_text()
                assert 'requirements-studio.txt' in setup and 'pipeline.json' in setup
                assert 'w2e' not in setup.lower()
                await page.get_by_role('link', name='Research monitor', exact=True).click()
                await page.wait_for_url(base + 'arxiv/')
                await page.wait_for_function("document.documentElement?.dataset.arxivReady==='true'")
                observations = json.loads((destination / 'arxiv/observations.json').read_text())
                for query in await page.locator('#arxiv-query option').evaluate_all('(opts)=>opts.map(o=>o.value)'):
                    await page.locator('#arxiv-query').select_option(query)
                    revisions = await page.locator('#arxiv-revision option').evaluate_all('(opts)=>opts.map(o=>o.value)')
                    for revision in revisions:
                        await page.locator('#arxiv-revision').select_option(revision)
                        assert await page.locator('#arxiv-ranking button').count() > 0
                    await page.locator('#arxiv-ranking button').first.click()
                    await expect(page.locator('#arxiv-detail')).to_be_visible()
                    await page.get_by_role('button', name='Close paper details').click()
                await page.locator('.deployment-details > summary').click()
                async with page.expect_download() as pending:
                    await page.get_by_role('link', name='Retained observations JSON', exact=True).click()
                downloaded = OUTPUT / 'observations.json'
                await (await pending.value).save_as(str(downloaded))
                assert json.loads(downloaded.read_text()) == observations
                checks.append('Navigation, About redirect, setup, all retained research revisions, inspection and exact observation download')
                for width in (1440, 390):
                    await page.set_viewport_size({'width':width, 'height':950 if width > 400 else 844})
                    for name, url in [('home',''), ('arxiv','arxiv/'), ('get-started','get-started/'), ('data','data/')]:
                        await page.goto(base + url)
                        if name == 'arxiv':
                            await page.wait_for_function("document.documentElement?.dataset.arxivReady==='true'")
                        assert await page.locator('.project-header nav a').all_text_contents() == ['Overview', 'Research monitor', 'Get started']
                        assert await page.locator('.project-footer').count() == 1
                        assert not await page.locator('a[href*="examples/"], a[href*="news/"], a[href*="w2e_filter"]').count()
                        assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth+1'), (width,name)
                        await page.screenshot(path=str(OUTPUT / f'{name}-{width}.png'), full_page=True)
                checks.append('Four public pages fit desktop and 390px mobile widths with shared navigation and footer')
                assert not errors, errors
                assert not bad_requests, bad_requests
                assert not bad_responses, bad_responses
                checks.append('No browser errors, remote resources, API requests or failed responses')
            finally:
                await context.close()
                await browser.close()
    archive = OUTPUT / 'vectraflow-public-site.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        archive_root = destination
        for path in sorted(archive_root.rglob('*')):
            if path.is_file():
                info = zipfile.ZipInfo(str(path.relative_to(archive_root)), date_time=(1980,1,1,0,0,0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                bundle.writestr(info,path.read_bytes())
    result={'archive_bytes':archive.stat().st_size,'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'status':'passed','checks':checks,'page_errors':errors,'blocked_requests':bad_requests,'failed_responses':bad_responses}
    (OUTPUT / 'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Local QA artifact directory')
    args = parser.parse_args()
    if args.output:
        OUTPUT = args.output.resolve()
    asyncio.run(run())
