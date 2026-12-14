"""Jetstream v2 frames over real local WebSockets and the maintained graph."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
from urllib.parse import urlsplit, parse_qs

import pytest
from pydantic import ValidationError
from websockets.asyncio.server import serve

from vectraflow.pipeline.jetstream import JetstreamRecords
from vectraflow.pipeline.sources import SourceError
from vectraflow.pipeline.spec import JetstreamSource, executable_plan
from vectraflow.pipeline.runtime import TraceSource, Trace, materialize
from tests.test_pipeline_sources import spec_for, settings
from tests.test_pipeline_contract import events
from tests.test_studio_api import client, start

DID = 'did:plc:aaaaaaaaaaaaaaaaaaaaaaaa'
PATH = '/xrpc/network.bsky.jetstream.subscribeEvents'


def message(seq, text='First', operation='create', *, rkey=None, **extra):
    payload = {'$type': 'network.bsky.jetstream.subscribeEvents#commit', 'seq': seq, 'did': DID,
               'time': '2026-11-15T20:00:00.123456Z', 'rev': '3synthetic',
               'operation': operation, 'collection': 'app.bsky.feed.post', 'rkey': rkey or f'post{seq}',
               'cid': 'synthetic-cid', 'record': {'$type': 'app.bsky.feed.post', 'text': text,
                                                'createdAt': '2026-11-15T19:59:00Z'}}
    payload.update(extra)
    return json.dumps({'$type': 'message', 'payload': payload})


def pipeline(url):
    spec = spec_for('http://unused/feed')
    spec['source'] = {'id': 'posts', 'type': 'jetstream', 'url': url,
                      'max_records': 3, 'max_duration_s': 5.0}
    return spec


@asynccontextmanager
async def socket_feed(mode='reconnect'):
    paths, sockets = [], []
    closed = asyncio.Event()
    async def handler(ws):
        paths.append(ws.request.path)
        sockets.append(ws)
        try:
            if mode == 'quiet':
                await ws.wait_closed()
            elif mode == 'malformed':
                await ws.send('secret://raw-provider-details')
                await ws.wait_closed()
            elif mode == 'oversize':
                await ws.send('x' * (1024 * 1024 + 1))
                await ws.wait_closed()
            elif mode == 'burst':
                for seq in range(1, 4):
                    await ws.send(message(seq))
                await ws.wait_closed()
            elif len(paths) == 1:
                await ws.send(message(1, 'First'))
                await ws.send(message(2, 'Edit', 'update', rkey='post1'))
                await ws.send(message(3, ''))
                await ws.close(code=1011, reason='temporary fixture disconnect')
            else:
                await ws.send(message(3, ''))  # inclusive replay of consumed cursor
                await ws.send(message(4, 'Reject'))
                await ws.send(message(5, operation='delete', rkey='post1', record=None, cid=None))
                await ws.send(message(6, 'Newest'))
                await ws.wait_closed()
        finally:
            closed.set()
    async with serve(handler, '127.0.0.1', 0, subprotocols=['xrpc.v1.json'], compression=None) as server:
        yield f'ws://127.0.0.1:{server.sockets[0].getsockname()[1]}{PATH}', paths, sockets, closed


@pytest.mark.asyncio
async def test_jetstream_studio_filter_topk_reconnect_provenance_and_cleanup():
    async with socket_feed() as (url, paths, sockets, _), client(settings()) as (http, manager):
        spec = pipeline(url)
        receipt = await start(http, spec)
        record = manager.runs[receipt['run_id']]
        await asyncio.wait_for(record.task, 12)
        snapshot = (await http.get(f'/api/runs/{record.id}')).json()
        assert snapshot['status'] == 'completed', snapshot['events'][-5:]
        assert snapshot['cleanup_complete']
        assert snapshot['counts']['arrivals'] == 3
        assert snapshot['counts']['decisions'] == 5
        assert snapshot['counts']['inference_errors'] == 0
        assert [e['data']['outcome'] for e in events(snapshot, 'filter_result')] == ['accepted', 'rejected', 'accepted']
        assert len(paths) == 2
        first, resumed = [parse_qs(urlsplit(path).query) for path in paths]
        assert first['collections'] == ['app.bsky.feed.post'] and first['kinds'] == ['commit']
        assert 'cursor' not in first and resumed['cursor'] == ['3']
        rankings = events(snapshot, 'ranking_update')
        assert len(rankings) == 2 and rankings[0]['data']['before_source_eof']
        assert rankings[-1]['data']['trigger_article_id'].endswith('/post6')
        assert events(snapshot, 'output')[-1]['data']['value']['rankings']['cuba-us']['items'] == rankings[-1]['data']['items']
        for article in snapshot['articles'].values():
            assert article['id'] == article['input_id'] == article['provenance']['uri']
            assert article['provenance']['did'] == DID
            assert article['provenance']['source_id'] == 'posts'
            assert article['published_at'] == '2026-11-15T19:59:00+00:00'
            assert article['provenance']['event_time'] == '2026-11-15T20:00:00.123456+00:00'
        source = record.materialized.nodes['posts']
        assert source.records.cursor == 6
        assert source.records.ignored['update'] == source.records.ignored['delete'] == 1
        assert source.records.ignored['replayed_event'] == 1
        assert source.records.socket is None and all(ws.close_code is not None for ws in sockets)
        assert all(op._task.done() for op in record.materialized.nodes.values())
        assert [event['seq'] for event in snapshot['events']] == list(range(1, snapshot['seq'] + 1))
        assert snapshot['plan']['runtime_nodes'][0]['record_source'] == 'JetstreamRecords'


@pytest.mark.asyncio
async def test_quiet_jetstream_is_continuous_and_cancellation_closes_socket():
    async with socket_feed('quiet') as (url, _, _, closed):
        spec = pipeline(url)
        spec['source'].update(max_records=None, max_duration_s=None)
        connected = asyncio.Event()
        run = await materialize(spec, settings=settings(), on_event=lambda event: connected.set()
                                if event['type'] == 'source_status' and event['data']['state'] == 'connected' else None)
        task = asyncio.create_task(run.execute())
        await asyncio.wait_for(connected.wait(), 5)
        assert not task.done() and not run.nodes['posts'].finished
        assert run.graph.idle_timeout_s is None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        await asyncio.wait_for(closed.wait(), 3)
        assert run.trace.events[-1]['type'] == 'cancelled'
        assert run.nodes['posts'].records.socket is None
        assert all(op._task.done() for op in run.nodes.values())


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,code', [('malformed', 'jetstream_invalid_json'), ('oversize', 'jetstream_message_too_large')])
async def test_bad_frames_fail_explicitly_without_raw_provider_data(mode, code):
    async with socket_feed(mode) as (url, _, _, _):
        run = await materialize(pipeline(url), settings=settings())
        result = await asyncio.wait_for(run.execute(), 8)
        assert result['status'] == 'failed'
        assert any(e['data'].get('code') == code for e in events(result, 'source_status'))
        assert 'secret://raw-provider-details' not in json.dumps(result)
        assert not events(result, 'article')
        assert run.nodes['posts'].records.socket is None


@pytest.mark.asyncio
async def test_jetstream_backpressure_keeps_cursor_behind_unaccepted_record():
    async with socket_feed('burst') as (url, _, _, _):
        source_spec = JetstreamSource(id='posts', type='jetstream', url=url, buffer_frames=1)
        trace = Trace(executable_plan(pipeline(url)))
        source = TraceSource(source_spec, [], trace, None)
        source.output_queue = asyncio.Queue(maxsize=1)
        blocked = asyncio.Event()
        trace.callback = lambda event: blocked.set() if event['type'] == 'article' and event['data']['article']['index'] == 1 else None
        task = asyncio.create_task(source.run())
        await asyncio.wait_for(blocked.wait(), 5)
        assert source.emitted_count == 1 and source.output_queue.qsize() == 1
        assert source.records.cursor == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert source.records.socket is None


@pytest.mark.parametrize('changes', [
    {'url': 'wss://user:password@host/xrpc/network.bsky.jetstream.subscribeEvents'},
    {'url': 'wss://host/subscribe'}, {'url': 'ws://public.example/xrpc/network.bsky.jetstream.subscribeEvents'},
    {'url': 'wss://host/xrpc/network.bsky.jetstream.subscribeEvents?token=secret'},
    {'buffer_frames': 0}, {'record_policy': 'apply_deletes'}, {'cursor': 10**15},
    {'wanted_dids': ['not-a-did']}, {'wanted_dids': [DID, DID]},
])
def test_unsupported_jetstream_specs_rejected_before_execution(changes):
    spec = pipeline('ws://localhost' + PATH)
    spec['source'].update(changes)
    with pytest.raises(ValidationError):
        executable_plan(spec)


@pytest.mark.parametrize('frame,code', [
    (b'compressed', 'jetstream_binary_unsupported'),
    ('[]', 'jetstream_invalid_envelope'),
    (json.dumps({'$type': 'message', 'payload': {'$type': 'network.bsky.jetstream.subscribeEvents#info', 'name': 'OutdatedCursor'}}), 'jetstream_cursor_unavailable'),
    (json.dumps({'$type': 'error', 'error': 'ConsumerTooSlow', 'message': 'private detail'}), 'jetstream_consumer_too_slow'),
])
def test_jetstream_protocol_failures_are_static(frame, code):
    adapter = JetstreamRecords(JetstreamSource(id='posts', type='jetstream'), lambda *args: None)
    with pytest.raises(SourceError) as exc:
        adapter.normalize(frame)
    assert str(exc.value) == code


@pytest.mark.asyncio
@pytest.mark.skipif(os.environ.get('VECTRAFLOW_JETSTREAM_SMOKE') != '1', reason='explicit bounded public Jetstream smoke')
async def test_public_jetstream_smoke():
    spec = pipeline('wss://jetstream.us-east.bsky.network' + PATH)
    spec['source']['max_duration_s'] = 10.0
    run = await materialize(spec, settings=settings())
    result = await asyncio.wait_for(run.execute(), 20)
    assert result['status'] == 'completed', result['events'][-4:]
    if not events(result, 'article'):
        pytest.skip('public WebSocket unavailable from this compute node within the bounded deadline')
    assert len(events(result, 'article')) == 3
    assert events(result, 'filter_result') and events(result, 'ranking_update')


def test_duplicate_post_uri_is_not_a_second_input_even_at_a_new_sequence():
    adapter = JetstreamRecords(JetstreamSource(id='posts', type='jetstream'), lambda *args: None)
    row, marker = adapter.normalize(message(1, rkey='same-post'))
    assert row['input_id'].endswith('/same-post')
    adapter.acknowledge(marker)
    row, marker = adapter.normalize(message(2, rkey='same-post'))
    assert row is None and marker == 2
    assert adapter.cursor == 1 and adapter.ignored['duplicate_post'] == 1
    adapter.acknowledge(marker)
    assert adapter.cursor == 2
