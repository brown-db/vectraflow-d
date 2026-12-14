"""Controlled HTTP arrivals through real Studio validation and ExecutionGraph."""
import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json
import hashlib
import os

import httpx
import pytest
from pydantic import ValidationError

from vectraflow.pipeline.spec import executable_plan, FeedSource
from vectraflow.pipeline.runtime import materialize
from vectraflow.pipeline.sources import RSSRecords, parse_feed
from vectraflow.watchlist.engine import Settings
from vectraflow.model.jev import create_jev_client
from tests.test_pipeline_contract import example, events
from tests.test_studio_api import client, start


def spec_for(url):
    spec = example()
    spec['source'] = {'id': 'news', 'type': 'rss', 'url': url, 'poll_interval_s': .1,
                      'max_records': 3, 'max_duration_s': 3.0}
    spec['steps'].insert(0, example('w2e_filter')['steps'][0])
    spec['steps'][0]['params']['threshold'] = .5
    spec['steps'][-1]['params'].update(k=1, eligibility_threshold=.5)
    return spec


def settings(fail=False):
    async def factory():
        c = create_jev_client('development-fake', 'http://fixture')
        await c._http_client.aclose()
        def endpoint(request):
            if fail:
                return httpx.Response(503)
            text = json.loads(request.content)['state']
            score = .1 if 'Reject' in text else .9 if 'Newest' in text else .7
            return httpx.Response(200, json={'model': 'development-fake', 'answers': {'q': {'noul': score}}})
        c._http_client = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
        return c
    return Settings(client_factory=factory, max_run_s=.01)  # RSS must not use the replay timeout


def rss(items):
    return ('<rss version="2.0"><channel>' + ''.join(
        f'<item><guid>{identity}</guid><title>{text}</title><pubDate>Sun, 08 Nov 2026 10:00:00 GMT</pubDate></item>'
        for identity, text in items) + '</channel></rss>').encode()


@asynccontextmanager
async def feed():
    calls = []
    async def respond(reader, writer):
        try:
            await reader.readuntil(b'\r\n\r\n')
            calls.append(1)
            n = len(calls)
            body = rss([('a', 'First'), ('b', 'Reject')] + ([('c', 'Newest')] if n >= 3 else []))
            status = b'503 Service Unavailable' if n == 2 else b'200 OK'
            writer.write(b'HTTP/1.1 ' + status + b'\r\nContent-Type: application/rss+xml\r\nContent-Length: ' + str(len(body)).encode() + b'\r\nConnection: close\r\n\r\n' + body)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()
    server = await asyncio.start_server(respond, '127.0.0.1', 0)
    try:
        yield f'http://127.0.0.1:{server.sockets[0].getsockname()[1]}/feed', calls
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_http_rss_filter_topk_studio_end_to_end():
    async with feed() as (url, polls), client(settings()) as (http, manager):
        spec = spec_for(url)
        receipt = await start(http, spec)
        record = manager.runs[receipt['run_id']]
        await asyncio.wait_for(record.task, 10)
        snapshot = (await http.get(f'/api/runs/{record.id}')).json()
        assert snapshot['status'] == 'completed', snapshot['events'][-3:]
        assert snapshot['cleanup_complete']
        source_eof = next(e for e in events(snapshot, 'source_status') if e['data']['state'] == 'eof')
        content = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in snapshot['articles'].values())
        assert source_eof['data']['input_sha256'] == hashlib.sha256(content.encode()).hexdigest()
        assert snapshot['provenance']['input_sha256'] is None
        assert len(polls) >= 3
        assert snapshot['counts']['arrivals'] == 3
        assert snapshot['counts']['decisions'] == 5  # rejected input never reaches top-k
        assert not snapshot['counts']['inference_errors']
        assert [e['data']['outcome'] for e in events(snapshot, 'filter_result')] == ['accepted', 'rejected', 'accepted']
        rankings = events(snapshot, 'ranking_update')
        assert len(rankings) == 2 and all(e['data']['before_source_eof'] for e in rankings[:1])
        assert all(e['step_id'] == 'cuba_watch' for e in rankings)
        assert rankings[-1]['lineage']['input_ids'] == [rankings[-1]['data']['trigger_article_id']]
        assert all(e['timing']['arrival_to_emission_s'] >= e['timing']['processing_s'] for e in rankings)
        outputs = events(snapshot, 'output')
        assert outputs[-1]['data']['value']['rankings']['cuba-us']['items'] == rankings[-1]['data']['items']
        assert rankings[-1]['data']['trigger_article_id'] in outputs[-1]['lineage']['input_ids']
        assert any(e['data']['state'] == 'retrying' for e in events(snapshot, 'source_status'))
        for article in snapshot['articles'].values():
            assert article['provenance']['feed_url'] == url
            assert article['published_at'] == '2026-11-08T10:00:00+00:00'
        run = record.materialized
        assert run.nodes['news'].emitted_count == 3
        assert run.graph.edges[run.nodes['cuba_filter']] == [run.nodes['cuba_watch']]
        assert all(op._task.done() for op in run.nodes.values())
        assert [e['seq'] for e in snapshot['events']] == list(range(1, snapshot['seq'] + 1))


@pytest.mark.asyncio
async def test_continuous_source_waits_then_cancels_without_eof():
    async with feed() as (url, _), client(settings()) as (http, manager):
        spec = spec_for(url)
        spec['source'].update(max_records=None, max_duration_s=None, poll_interval_s=3600.0)
        seen = asyncio.Event()
        run = await materialize(spec, settings=settings(), on_event=lambda e: seen.set() if e['type'] == 'ranking_update' else None)
        task = asyncio.create_task(run.execute())
        await asyncio.wait_for(seen.wait(), 5)
        assert not task.done() and not run.nodes['news'].finished
        waiting = [e for e in run.trace.events if e['type'] == 'source_status' and e['data']['state'] == 'waiting_for_poll']
        assert waiting[-1]['data']['retry_in_s'] == 3600.0
        assert run.graph.idle_timeout_s is None and run.graph.retain_results is False
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert run.trace.events[-1]['type'] == 'cancelled'
        assert all(op._task.done() for op in run.nodes.values())
        assert run.nodes['news'].records.client.is_closed
        assert not any(e['data']['state'] == 'eof' for e in run.trace.events if e['type'] == 'source_status')


@pytest.mark.asyncio
async def test_empty_feed_duration_and_private_error_retry():
    source = FeedSource(id='news', type='rss', url='http://local/feed', poll_interval_s=.1, max_duration_s=.2)
    adapter = RSSRecords(source, lambda *args: None, client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503))))
    spec = spec_for(source.url)
    spec['source'] = source.model_dump()
    run = await materialize(spec, settings=settings())
    await run.nodes['news'].records.aclose()
    run.nodes['news'].records = adapter
    result = await asyncio.wait_for(run.execute(), 5)
    assert result['status'] == 'completed'
    assert not events(result, 'article')
    assert adapter.client.is_closed


@pytest.mark.asyncio
async def test_cancelled_poll_is_an_attempt_without_a_false_failure():
    entered = asyncio.Event()
    async def endpoint(request):
        entered.set()
        await asyncio.Future()
    source = FeedSource(id='news', type='rss', url='http://local/feed', poll_interval_s=.1)
    statuses = []
    adapter = RSSRecords(source, lambda state, data: statuses.append(data),
                         client=httpx.AsyncClient(transport=httpx.MockTransport(endpoint)))
    task = asyncio.create_task(anext(adapter.__aiter__()))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert adapter.statistics['poll_attempts'] == 1
    assert adapter.statistics['poll_successes'] == adapter.statistics['poll_failures'] == 0
    assert statuses[-1]['statistics'] == adapter.statistics
    assert adapter.client.is_closed


@pytest.mark.asyncio
async def test_external_inference_failure_is_visible_and_cleaned():
    async with feed() as (url, _):
        spec = spec_for(url)
        spec['source']['max_records'] = 2
        run = await materialize(spec, settings=settings(fail=True))
        result = await asyncio.wait_for(run.execute(), 5)
        assert result['status'] == 'failed'
        assert events(result, 'decision')[0]['data']['outcome'] == 'error'
        assert not events(result, 'ranking_update')
        assert run.nodes['news'].records.client.is_closed


def test_atom_normalization_stability_and_url_redaction():
    body = b'''<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>urn:test:one</id><title>Title</title><summary>&lt;p&gt;Body&lt;/p&gt;</summary><updated>2026-11-08T12:00:00Z</updated><link href="https://user:secret@example.org/story?token=secret"/></entry></feed>'''
    a = parse_feed(body, 'http://local/feed')[0]
    assert a['id'] == parse_feed(body, 'http://local/feed')[0]['id']
    assert a['text'] == 'Title\nBody'
    assert a['published_at'] == '2026-11-08T12:00:00+00:00'
    assert 'secret' not in json.dumps(a)
    with pytest.raises(ValueError):
        parse_feed(b'<!DOCTYPE feed><feed/>', 'http://local/feed')
    with pytest.raises(ValueError):
        parse_feed('<!DOCTYPE feed [<!ENTITY x "expanded">]><feed><entry><title>&x;</title></entry></feed>'.encode('utf-16'), 'http://local/feed')
    assert a['provenance']['original_id'] == 'urn:test:one'


@pytest.mark.asyncio
async def test_cumulative_poll_counters_survive_expiry_and_keep_history_skips_separate():
    from vectraflow.pipeline.runtime import Trace
    raw = spec_for('http://local/feed')
    raw['source'].update(initial_max_records=1, max_records=2)
    raw['history'] = {'server_events': 1, 'browser_events': 1}
    plan = executable_plan(raw)
    trace = Trace(plan)
    bodies = [None, [('a', 'First'), ('a', 'First'), ('b', 'Second')],
              [('a', 'First'), ('b', 'Second')],
              [('a', 'First'), ('b', 'Second'), ('c', 'Third')]]
    def endpoint(request):
        items = bodies.pop(0)
        return httpx.Response(503) if items is None else httpx.Response(200, content=rss(items))
    def status(state, data):
        trace.emit('source_status', {'state': state, 'source_type': 'rss', **data}, 'news')
    adapter = RSSRecords(FeedSource.model_validate(raw['source']), status,
                         client=httpx.AsyncClient(transport=httpx.MockTransport(endpoint)))
    rows = [row async for row in adapter]
    assert [row['text'] for row in rows] == ['First', 'Third']
    # Cancellation/EOF from the graph contains no adapter statistics; totals persist.
    status('eof', {})
    snapshot = trace.history.snapshot(trace.id)
    assert len(snapshot['events']) == 1 and snapshot['history']['truncated']
    assert snapshot['sources']['news']['statistics'] == dict(
        poll_attempts=4, poll_successes=3, poll_failures=1,
        received_records=8, within_response_duplicates=1,
        dedup_suppressed=4, skipped_history=1)
    assert adapter.client.is_closed


@pytest.mark.parametrize('url', ['file:///tmp/test', 'https://user:password@host/feed', 'https://host/feed?token=secret'])
def test_credential_urls_rejected_without_network(url):
    with pytest.raises(ValidationError):
        executable_plan(spec_for(url))


def test_typed_linear_composition_and_special_bindings():
    spec = example()
    f = example('w2e_filter')['steps'][0]
    spec['steps'] = [{**f, 'id': f'filter_{i}'} for i in range(3)] + spec['steps']
    plan = executable_plan(spec)
    assert len(plan['runtime_nodes']) == 6
    assert plan['steps'][-1]['input_type'] == 'article.v1'
    bad = deepcopy(spec)
    bad['steps'].append({**f, 'id': 'invalid'})
    with pytest.raises(ValidationError, match='upstream produces ranking_progress.v1'):
        executable_plan(bad)
    windows = example('mide_windows')
    windows['steps'].insert(0, f)
    plan = executable_plan(windows)
    assert plan['steps'][-1]['binding']['node_id'] == plan['steps'][-2]['binding']['node_id']


@pytest.mark.asyncio
async def test_dedup_lru_response_limit_and_cancellation():
    spec = FeedSource(id='news', type='rss', url='http://local/feed', poll_interval_s=.1, dedup_capacity=2)
    body = rss([('a', 'First'), ('b', 'Second')])
    adapter = RSSRecords(spec, lambda *args: None, client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=body))))
    iterator = adapter.__aiter__()
    assert (await anext(iterator))['index'] == 0
    assert (await anext(iterator))['index'] == 1
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(anext(iterator), .25)
    assert len(adapter.seen) <= 2 and adapter.client.is_closed


@pytest.mark.asyncio
@pytest.mark.skipif(os.environ.get('VECTRAFLOW_PUBLIC_FEED_SMOKE') != '1', reason='explicit public network smoke')
async def test_public_feed_smoke():
    spec = spec_for('https://feeds.bbci.co.uk/news/rss.xml')
    spec['source'].update(max_records=3, max_duration_s=20.0)
    run = await materialize(spec, settings=settings())
    result = await asyncio.wait_for(run.execute(), 30)
    assert result['status'] == 'completed'
    if not events(result, 'article'):
        pytest.skip('public feed unavailable from this compute node; retry events retained')
    assert events(result, 'filter_result') and events(result, 'ranking_update')


@pytest.mark.asyncio
async def test_source_backpressure_and_cancel_with_full_queue():
    from vectraflow.pipeline.runtime import Trace, TraceSource
    spec = spec_for('http://local/feed')
    spec['source'].update(max_records=None, max_duration_s=None)
    plan = executable_plan(spec)
    from vectraflow.pipeline.spec import PipelineSpec
    trace = Trace(plan)
    source = TraceSource(PipelineSpec.model_validate(spec).source, [], trace, None)
    await source.records.aclose()
    source.records = RSSRecords(source.spec, source.status, client=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=rss([('a', 'First'), ('b', 'Second'), ('c', 'Third')])))))
    source.output_queue = asyncio.Queue(maxsize=1)
    blocked = asyncio.Event()
    trace.callback = lambda e: blocked.set() if e['type'] == 'article' and e['data']['article']['index'] == 1 else None
    task = asyncio.create_task(source.run())
    await asyncio.wait_for(blocked.wait(), 3)
    assert source.output_queue.qsize() == source.emitted_count == 1
    assert len(source.records.seen) == 2  # third record has not been pulled
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 3)
    assert source.records.client.is_closed


@pytest.mark.asyncio
async def test_oversized_http_response_emits_sanitized_retry():
    spec = FeedSource(id='news', type='rss', url='http://local/feed', poll_interval_s=.1)
    statuses = []
    adapter = RSSRecords(spec, lambda state, data: statuses.append((state, data)), client=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b'private-response'))))
    adapter.max_response_bytes = 1
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(anext(adapter.__aiter__()), .1)
    retry = next(data for state, data in statuses if state == 'retrying')
    assert retry['code'] == 'feed_poll_failed'
    assert retry['statistics']['poll_attempts'] == retry['statistics']['poll_failures'] == 1
    assert retry['statistics']['poll_successes'] == retry['statistics']['received_records'] == 0
    assert 'private-response' not in json.dumps(statuses)
    assert adapter.client.is_closed


def test_initial_history_count_age_and_unknown_dates():
    from datetime import datetime, timezone
    source = FeedSource(id='news', type='rss', url='http://local/feed', initial_max_records=2,
                        initial_max_age_hours=2.0)
    # Selection is by recency; selected arrivals retain document order.
    rows = [
        {'input_id': 'old', 'published_at': '2026-11-15T08:00:00+00:00'},
        {'input_id': 'recent', 'published_at': '2026-11-15T11:00:00+00:00'},
        {'input_id': 'undated', 'published_at': ''},
        {'input_id': 'newest', 'published_at': '2026-11-15T12:00:00+00:00'},
        {'input_id': 'invalid', 'published_at': 'not a date'},
    ]
    # No client/network is needed for the history selection contract.
    adapter = object.__new__(RSSRecords)
    adapter.spec = source
    chosen = adapter.initial_records(rows, now=datetime(2026, 11, 15, 12, tzinfo=timezone.utc))
    assert [row['input_id'] for row in chosen] == ['recent', 'newest']
    source.initial_max_age_hours = None
    chosen = adapter.initial_records(rows)
    assert [row['input_id'] for row in chosen] == ['recent', 'newest']


@pytest.mark.asyncio
@pytest.mark.parametrize('initial_limit', [0, 2])
async def test_history_limits_keep_polling_without_importing_skipped_items(initial_limit):
    polls = []
    def endpoint(request):
        polls.append(1)
        rows = [(str(i), f'Article {i}') for i in range(5)]
        if len(polls) >= 3:
            rows.append(('new', 'New arrival'))
        return httpx.Response(200, content=rss(rows))
    source = FeedSource(id='news', type='rss', url='http://local/feed', poll_interval_s=.1,
                        initial_max_records=initial_limit)
    statuses = []
    adapter = RSSRecords(source, lambda state, data: statuses.append((state, data)),
                         client=httpx.AsyncClient(transport=httpx.MockTransport(endpoint)))
    iterator = adapter.__aiter__()
    try:
        initial = [await asyncio.wait_for(anext(iterator), 2) for _ in range(initial_limit)]
        assert len(initial) == initial_limit
        later = await asyncio.wait_for(anext(iterator), 2)
        assert later['text'] == 'New arrival'
        assert later['index'] == initial_limit
        assert len(polls) == 3
        first = next(data for state, data in statuses if state == 'initial_snapshot')
        assert first == {'available': 5, 'selected': initial_limit, 'skipped_history': 5 - initial_limit,
                         'statistics': dict(poll_attempts=1, poll_successes=1, poll_failures=0,
                                            received_records=5, within_response_duplicates=0,
                                            dedup_suppressed=0, skipped_history=5 - initial_limit)}
        assert adapter.statistics == dict(poll_attempts=3, poll_successes=3, poll_failures=0,
                                          received_records=16, within_response_duplicates=0,
                                          dedup_suppressed=10, skipped_history=5 - initial_limit)
    finally:
        await iterator.aclose()
    assert adapter.client.is_closed


@pytest.mark.parametrize('changes', [{'initial_max_records': -1}, {'initial_max_records': 2001}, {'initial_max_age_hours': 0.0}])
def test_initial_history_invalid_bounds_fail_validation(changes):
    spec = spec_for('http://local/feed')
    spec['source'].update(changes)
    with pytest.raises(ValidationError):
        executable_plan(spec)
