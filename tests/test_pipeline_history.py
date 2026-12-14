"""Expiry must affect inspection only, including the actual maintained graph."""
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from vectraflow.pipeline.api import Record, create_app
from vectraflow.pipeline.history import IdentitySequence
from vectraflow.pipeline.runtime import Trace, materialize
from vectraflow.pipeline.spec import PipelineSpec, executable_plan
from tests.test_pipeline_contract import example, endpoint_settings
from tests.test_pipeline_sources import feed, spec_for, settings
from tests.test_studio_api import client, start


def small(spec, server=3, browser=2):
    spec['history'] = dict(server_events=server, browser_events=browser)
    return spec


def test_limits_are_strict_and_separate_from_initial_import():
    spec = small(example())
    assert PipelineSpec.model_validate(spec).history.server_events == 3
    for value in [0, -1, 50001, True, 2.5]:
        bad = deepcopy(spec)
        bad['history']['server_events'] = value
        with pytest.raises(ValidationError):
            executable_plan(bad)
    external = small(spec_for('https://rss.arxiv.org/rss/cs.AI'))
    external['source']['initial_max_records'] = 500
    assert executable_plan(external)['spec']['source']['initial_max_records'] == 500


def test_expired_events_do_not_erase_counts_timings_provenance_or_ranked_text():
    plan = executable_plan(small(example(), 2))
    run = Record(plan)
    trace = Trace(plan, run.accept)
    trace.id = run.id
    trace.emit('run_started', {'models': {'decision': {'backend': 'fake'}}})
    trace.emit('source_status', {'transport':'websocket','state':'connected','cursor':42,'ignored':{'update':1}}, 'source')
    trace.emit('article', {'article': {'id': 'best', 'text': 'Pinned ranked text'}}, 'source')
    trace.emit('ranking_update', {'query_id': 'q', 'items': [{'article_id': 'best', 'rank': 1, 'score': .9}], 'revision': 1}, 'cuba_watch')
    for i in range(20):
        trace.emit('article', {'article': {'id': str(i), 'text': 'recent'}}, 'source')
        trace.emit('decision', {'outcome': 'error' if i == 0 else 'eligible'}, 'cuba_watch', timing={'processing_s': i/10})
    snapshot = run.snapshot()
    assert len(run.events) == len(trace.events) == 2
    assert snapshot['seq'] == 44 and snapshot['history']['expired'] == 42
    assert snapshot['history']['first_seq'] == 43
    assert snapshot['counts'] == dict(arrivals=21, decisions=20, inference_errors=1, ranking_updates=1, windows=0)
    assert snapshot['articles']['best']['text'] == 'Pinned ranked text'
    assert len(snapshot['articles']) <= 3
    assert snapshot['steps']['cuba_watch']['timing']['processing_s']['samples'] == 20
    assert snapshot['steps']['cuba_watch']['timing']['processing_s']['mean'] == pytest.approx(.95)
    assert snapshot['provenance']['models']['decision']['backend'] == 'fake'
    assert snapshot['sources']['source']['websocket']['cursor']==42
    assert trace.errors == trace.errors_by_step['cuba_watch'] == 1
    assert snapshot['errors'][0]['seq'] < snapshot['history']['first_seq']


def test_ordered_input_accounting_is_constant_space_and_not_truncated():
    left, right = IdentitySequence(), IdentitySequence()
    left.extend(str(i) for i in range(10000))
    right.extend(str(i) for i in range(10000))
    assert len(left) == 10000 and left == right
    right.append('extra')
    assert left != right
    assert IdentitySequence() == []
    a, b = IdentitySequence(), IdentitySequence()
    a.extend(['ab', 'c']); b.extend(['a', 'bc'])
    assert a != b


@pytest.mark.asyncio
async def test_rss_graph_and_sse_refresh_after_expiry():
    async with feed() as (url, _), client(settings()) as (http, manager):
        created = await start(http, small(spec_for(url), 3, 2))
        run = manager.active
        await asyncio.wait_for(run.task, 10)
        snapshot = (await http.get(f'/api/runs/{run.id}')).json()
        assert snapshot['status'] == 'completed' and snapshot['cleanup_complete']
        assert snapshot['counts']['arrivals'] == 3 and snapshot['counts']['decisions'] == 5
        assert snapshot['counts']['ranking_updates'] == 2
        assert snapshot['history']['truncated'] and len(snapshot['events']) == 3
        assert len(run.materialized.trace.events) == 3
        assert len(run.materialized.watch.events) == 3
        assert len(run.materialized.bindings['cuba_watch']._eval_records) <= 3
        assert len(run.materialized.bindings['cuba_watch']._actual_results) <= 3
        assert len(run.materialized.bindings['cuba_watch'].jev_metrics.latencies) <= 3
        metrics=run.materialized.bindings['cuba_filter'].jev_metrics
        assert metrics is None or len(metrics.latencies)<=3
        assert snapshot['sources']['news']['initial_snapshot']['selected'] == 2
        assert snapshot['sources']['news']['latest']['state'] == 'eof'
        rank = snapshot['watchlists']['cuba_watch']['cuba-us']
        assert rank['items'][0]['article_id'] in snapshot['articles']
        # Old cursors receive one atomic authoritative reset, never a broken suffix.
        response = await http.get(f'/api/runs/{run.id}/events?after=0')
        frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        assert frames == [snapshot] and 'event: snapshot\n' in response.text
        response = await http.get(f'/api/runs/{run.id}/events', headers={'Last-Event-ID': f'{run.id}:1'})
        assert 'event: snapshot\n' in response.text
        cursor = snapshot['events'][0]['seq'] - 1
        response = await http.get(f'/api/runs/{run.id}/events?after={cursor}')
        frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        assert frames == snapshot['events']
        assert (await http.get(f'/api/runs/{run.id}/events?after={snapshot["seq"]+1}')).status_code == 422
        assert (await http.get('/api/runs')).json()['runs'][-1]['seq'] == snapshot['seq']


@pytest.mark.asyncio
async def test_low_limit_failure_remains_failure_after_decision_expires():
    spec = small(example('w2e_filter'), 1, 1)
    cfg, _ = endpoint_settings(spec, fail='all')
    run = await materialize(spec, settings=cfg)
    result = await run.execute()
    assert result['status'] == 'failed'
    assert result['snapshot']['counts']['inference_errors'] == 1
    assert result['snapshot']['steps']['cuba_filter']['event_types']['filter_result'] == 1
    assert len(run.trace.events) == 1
    assert run.trace.errors_by_step['cuba_filter'] == 1


@pytest.mark.asyncio
async def test_window_assignment_survives_expiry_without_losing_active_members():
    spec = small(example('mide_windows'), 1, 1)
    spec['steps'][0]['params']['max_window_size'] = 3
    cfg, _ = endpoint_settings(spec, continuity=.99)
    observed = []
    run = await materialize(spec, settings=cfg, on_event=observed.append)
    result = await run.execute()
    assert result['status'] == 'completed'
    windows = [e for e in observed if e['type'] == 'window']
    assert [w['data']['count'] for w in windows] == [3, 3]
    assert result['snapshot']['counts']['windows'] == 2
    assert len(result['snapshot']['windows']) == 1
    assigner = run.bindings['stories']
    assert len(assigner.completed_windows) <= 1
    assert len(assigner._closed_ids) <= 1
    assert len(run.bindings['important'].seen) == 6
    metrics=run.bindings['important'].selector._get_topk_instance().jev_metrics
    assert len(metrics.latencies)<=1 and metrics.total_requests==6
    assert run.plan['steps'][0]['binding']['node_id'] == run.plan['steps'][1]['binding']['node_id']


def test_research_monitor_is_an_existing_composition_with_explicit_fake_inference():
    spec=json.loads((Path(__file__).resolve().parents[1]/'examples/pipelines/arxiv_research.json').read_text())
    plan=executable_plan(spec)
    assert [s['op'] for s in plan['steps']]==['sem_filter','sem_topk']
    assert plan['source_lifecycle']=='continuous_until_cancelled'
    assert plan['spec']['source']['initial_max_age_hours'] is None
    assert plan['spec']['models']['decision']['backend']=='fake'
    assert len(plan['spec']['steps'][1]['params']['questions'])==2


@pytest.mark.asyncio
@pytest.mark.skipif(os.environ.get('VECTRAFLOW_ARXIV_SMOKE')!='1', reason='explicit public arXiv smoke')
async def test_public_arxiv_monitor_smoke():
    spec=json.loads((Path(__file__).resolve().parents[1]/'examples/pipelines/arxiv_research.json').read_text())
    spec['source'].update(initial_max_records=5,max_records=5,max_duration_s=8.0)
    run=await materialize(spec,settings=settings())
    result=await asyncio.wait_for(run.execute(),20)
    assert result['status']=='completed'
    snapshot=result['snapshot']
    initial=snapshot['sources'].get('arxiv',{}).get('initial_snapshot')
    if initial is None:
        pytest.skip('Public arXiv unavailable from compute node; bounded run and retry statuses completed')
    print(f"arXiv public snapshot: available={initial['available']}, selected={initial['selected']}, arrivals={snapshot['counts']['arrivals']} (fake inference)")
    artifact=Path('.verification/history-config-qa/arxiv-smoke.json')
    artifact.parent.mkdir(parents=True,exist_ok=True)
    artifact.write_text(json.dumps(dict(available=initial['available'],selected=initial['selected'],arrivals=snapshot['counts']['arrivals'],status=result['status'],inference='fake'),indent=2)+'\n')
    assert 0<=snapshot['counts']['arrivals']<=5


@pytest.mark.asyncio
@pytest.mark.parametrize('with_filter',[False,True])
async def test_one_event_limit_preserves_early_winner_despite_source_prefetch(with_filter):
    spec=small(example(),1,1)
    spec['steps'][0]['params'].update(k=1,eligibility_threshold=.5)
    if with_filter:
        filtering=example('w2e_filter')['steps'][0]
        filtering['params']['threshold']=0.0
        spec['steps'].insert(0,filtering)
    cfg,_=endpoint_settings(spec,scores=[.99,.1,.1,.1,.1,.1])
    observed=[]
    run=await materialize(spec,settings=cfg,on_event=observed.append)
    result=await run.execute()
    snapshot=result['snapshot']
    assert result['status']=='completed'
    winner=snapshot['watchlists']['cuba_watch']['cuba-us']['items'][0]['article_id']
    assert winner==run.rows[0]['id']
    assert snapshot['articles'][winner]['text']==run.rows[0]['text']
    ranking=next(e for e in observed if e['type']=='ranking_update')
    assert ranking['data']['ranked_articles'][0]['id']==winner
    assert not any(key.startswith('_') for key in ranking['data']['ranked_articles'][0])
    assert snapshot['counts']['arrivals']==6
    assert snapshot['counts']['decisions']==(12 if with_filter else 6)
    assert len(run.trace.events)==1
    assert len(run.bindings['cuba_watch'].jev_metrics.latencies)==1
    assert run.bindings['cuba_watch'].jev_metrics.total_requests==6


@pytest.mark.asyncio
async def test_expiry_while_sse_is_open_refreshes_before_further_delivery():
    app=create_app(settings())
    run=Record(executable_plan(small(example(),2,1)))
    app.state.manager.runs[run.id]=run
    for i in range(2):
        run.emit('article',{'article':{'id':str(i),'text':'before reconnect gap'}})
    endpoint=next(route.endpoint for route in app.routes if getattr(route,'path',None)=='/api/runs/{run_id}/events')
    response=await endpoint(run.id,after=0,last_event_id=None)
    stream=response.body_iterator
    first=await anext(stream)
    assert 'event: article' in first and ':1\n' in first
    for i in range(2,10):
        run.emit('article',{'article':{'id':str(i),'text':'while client is slow'}})
    # The original pending copy can finish before a reset; no sequence is
    # fabricated or counted twice even though the server tail moved meanwhile.
    second=await anext(stream)
    assert ':2\n' in second
    reset=await anext(stream)
    assert 'event: snapshot\n' in reset
    snapshot=json.loads(next(line[6:] for line in reset.splitlines() if line.startswith('data: ')))
    assert snapshot['seq']==10 and snapshot['counts']['arrivals']==10
    assert [e['seq'] for e in snapshot['events']]==[9,10]
    run.emit('cleanup_complete',{'status':'completed'})
    final=await anext(stream)
    assert 'event: cleanup_complete' in final and ':11\n' in final
    with pytest.raises(StopAsyncIteration):
        await anext(stream)


@pytest.mark.asyncio
async def test_configured_research_questions_execute_over_controlled_arrivals():
    spec=json.loads((Path(__file__).resolve().parents[1]/'examples/pipelines/arxiv_research.json').read_text())
    async with feed() as (url,_):
        spec['source'].update(url=url,poll_interval_s=.1,max_records=3,max_duration_s=3.0)
        spec['history']=dict(server_events=2,browser_events=1)
        run=await materialize(spec,settings=settings())
        result=await run.execute()
    snapshot=result['snapshot']
    assert result['status']=='completed'
    assert snapshot['counts']['arrivals']==3 and snapshot['counts']['decisions']==7
    assert snapshot['steps']['research_filter']['event_types']['filter_result']==3
    rankings=snapshot['watchlists']['research_watch']
    assert set(rankings)=={'semantic-streams','efficient-inference'}
    assert all(len(rank['items'])==2 for rank in rankings.values())
    assert all(item['article_id'] in snapshot['articles'] for rank in rankings.values() for item in rank['items'])
    assert snapshot['history']['truncated'] and len(snapshot['events'])==2
