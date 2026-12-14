"""Reference lifecycle through real maintained filters, windows and prompt heaps."""

import asyncio
from copy import deepcopy
import json

import httpx
import pytest
from pydantic import ValidationError

from vectraflow.model.jev import create_jev_client
from vectraflow.op.cts_filter.jev import CtsJevFilterOp
from vectraflow.op.cts_topk.jev import CtsJevTopKOp
from vectraflow.pipeline.runtime import materialize, load_source
from vectraflow.pipeline.spec import PipelineSpec, executable_plan
from tests.test_pipeline_contract import example, events
from tests.test_pipeline_map import settings_fixture
from tests.test_studio_api import client, validate, start


def spec_fixture(*, standalone=False):
    spec = example('w2e_retrieval')
    spec['source']['arrival_rate'] = 20.0
    spec['models']['writer'].update(model='fixture-writer', checkpoint='revision-1')
    spec['steps'][1]['params'].update(threshold=0.0)
    spec['steps'][-1]['params']['k'] = 1
    if standalone:
        spec['steps'] = spec['steps'][:1]
    return spec


def settings(spec, *, template='Does this article describe a development involving {country}?',
             scores=None, fail=None, block=None, template_block=None):
    cfg, generation, writers = settings_fixture(spec, output={'template': template}, block=template_block)
    calls, clients, visits = [], [], {}
    rows = load_source(PipelineSpec.model_validate(spec).source)
    by_text = {r['text'].strip(): i for i, r in enumerate(rows)}
    defaults = {'cuba': [.9, .8, .1, .7, .6, .4], 'us': [.9, .2, .8, .7, .2, .9],
                'uk': [.2, .9, .8, .7, .9, .1]}
    scores = defaults if scores is None else scores

    async def factory():
        provider = create_jev_client('development-fake', 'http://retrieval.fixture')
        await provider._http_client.aclose()
        async def endpoint(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'models': [{'name': 'development-fake', 'run': 'fixture'}]})
            body = json.loads(request.content)
            question, state = body['questions']['q']['instructions'], body['state']
            boundary = state.startswith('Previous:\n')
            entity = 'cuba' if '"Cuba"' in question else 'us' if '"United States"' in question else 'uk'
            index = None if boundary else by_text[state]
            key = (question, state)
            visits[key] = visits.get(key, 0) + 1
            phase = 'boundary' if boundary else 'rank' if visits[key] > 1 else 'route'
            calls.append((phase, entity, index))
            if block and phase == block[0]:
                block[1].set()
                await asyncio.Event().wait()
            if fail == phase or fail == 'later_rank' and phase == 'rank' and index >= 3:
                return httpx.Response(503)
            score = .9 if boundary else scores[entity][index]
            return httpx.Response(200, json={'model': 'development-fake', 'answers': {'q': {'noul': score}}})
        provider._http_client = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
        clients.append(provider)
        return provider
    cfg.client_factory = factory
    cfg.max_run_s = 15
    return cfg, generation, calls, writers, clients


@pytest.mark.asyncio
async def test_reference_lifecycle_overlap_and_independent_window_topk_reset():
    spec = spec_fixture()
    for _ in range(2):
        cfg, generation, calls, writers, clients = settings(spec)
        run = await materialize(spec, settings=cfg)
        assert not run.bindings['route'].store.templates
        assert run.plan['runtime_edges'] == [['news','route'], ['route','stories'], ['stories','results']]
        assert run.plan['steps'][-1]['binding']['node_id'] == 'stories'
        assert run.plan['steps'][0]['reference_binding'] == PipelineSpec.model_validate(spec).references.model_dump()
        result = await run.execute()
        assert result['status'] == 'completed'
        assert len(generation) == len(events(result, 'template_result')) == 1
        routed = events(result, 'reference_routes')
        assert len(routed) == 6 and len(routed[0]['data']['matches']) == 2
        assert not any(m['entity_id'] == 'uk' for e in routed[:2] for m in e['data']['matches'])
        assert not any(m['entity_id'] == 'us' for e in routed[4:] for m in e['data']['memberships'])
        changes = events(result, 'reference_change')
        assert [e['data']['change'] for e in changes] == ['insert','insert','insert','remove']
        assert [e['data']['before_input'] for e in changes] == [None,None,2,4]
        outputs = events(result, 'output')
        assert len(outputs) == 2
        first, second = [o['data']['value'] for o in outputs]
        assert [first['reason'], second['reason']] == ['size', 'eof']
        assert [[r['entity_id'] for r in w['rankings']] for w in [first,second]] == [['cuba','us','uk'], ['cuba','uk']]
        assert [[r['selected'][0]['index'] for r in w['rankings']] for w in [first,second]] == [[0,0,2], [3,4]]
        assert first['rankings'][2]['candidate_input_ids'] == [run.rows[2]['input_id']]
        assert first['rankings'][0]['selected'][0]['score'] == .9
        for output, window, group in zip(outputs, [first,second], [run.rows[:3],run.rows[3:]]):
            assert output['data']['kind'] == 'reference_rankings'
            assert output['lineage']['input_ids'] == [r['input_id'] for r in group]
            assert output['lineage']['reference_relation_id'] == 'countries'
            assert output['lineage']['reference_ids'] == window['reference_ids']
            assert all(x >= window['processing_s'] >= 0 for x in output['timing']['arrival_to_emission_s'])
        assert routed[0]['data']['before_source_eof']
        router = run.bindings['route']
        assert router.seen == router.emitted == run.bindings['rank'].seen
        assert all(isinstance(op, CtsJevFilterOp) and op.strict_errors for op in router.filters.values())
        assert len(router.filters) == len(router.store.active) == 2
        assert run.bindings['rank'].active_selectors == []
        assert all(c._http_client.is_closed for c in writers+clients)
        assert 'retrieval.fixture' not in json.dumps(result)
        assert all(e['lineage']['reference_ids'] for e in events(result,'decision') if e['step_id'] != 'stories')


@pytest.mark.asyncio
async def test_heap_state_is_bounded_and_reset_after_each_prompt(monkeypatch):
    observed, reset = [], CtsJevTopKOp.reset
    def checked_reset(op):
        assert op.heaps.n_prompts == 1
        assert all(len(heap) <= op.k for heap in op.heaps.heaps)
        assert len(op._eval_records) <= 3
        observed.append(len(op._eval_records))
        reset(op)
        assert not op._eval_records and not any(op.heaps.heaps)
    monkeypatch.setattr(CtsJevTopKOp, 'reset', checked_reset)
    cfg, *_ = settings(spec_fixture())
    result = await (await materialize(spec_fixture(), settings=cfg)).execute()
    assert result['status'] == 'completed' and len(observed) == 5


@pytest.mark.asyncio
async def test_empty_relation_and_no_match_emit_explicit_empty_rankings():
    spec = spec_fixture()
    spec['references'].update(rows=[], changes=[])
    cfg, generation, calls, *_ = settings(spec)
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result['status'] == 'completed' and len(generation) == 1
    assert all(e['data']['value']['rankings'] == [] for e in events(result,'output'))
    assert not [call for call in calls if call[0] != 'boundary']
    spec = spec_fixture()
    cfg, _, calls, *_ = settings(spec, scores={name:[.1]*6 for name in ['cuba','us','uk']})
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result['status'] == 'completed'
    assert all(not r['selected'] for e in events(result,'output') for r in e['data']['value']['rankings'])
    assert not [call for call in calls if call[0] == 'rank']


@pytest.mark.asyncio
async def test_reinserted_entity_has_new_instance_and_does_not_reuse_old_candidates():
    spec = spec_fixture()
    spec['references']['changes'] = [
        {'op':'remove','before_input':1,'entity_id':'cuba'},
        {'op':'insert','before_input':2,'row':{'id':'cuba','value':{'country':'Cuba'}}}]
    cfg, generation, *_ = settings(spec, scores={name:[.9]*6 for name in ['cuba','us','uk']})
    run = await materialize(spec, settings=cfg)
    result = await run.execute()
    assert result['status'] == 'completed' and len(generation) == 1
    cuba = next(r for r in events(result,'output')[0]['data']['value']['rankings'] if r['entity_id']=='cuba')
    assert cuba['version'] == 2 and cuba['prompt_instance_id'].endswith(':cuba:2')
    assert cuba['candidate_input_ids'] == [run.rows[2]['input_id']]


@pytest.mark.asyncio
async def test_standalone_routes_include_all_overlapping_matches_and_no_match_envelopes():
    spec = spec_fixture(standalone=True)
    cfg, *_ = settings(spec)
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result['status'] == 'completed' and len(events(result,'output')) == 6
    assert len(events(result,'output')[0]['data']['value']['reference_matches']) == 2
    assert not events(result,'retrieval_result')
    assert events(result,'output')[-1]['data']['value']['reference_matches'] == []
    assert all(e['data']['kind'] == 'reference_routes' for e in events(result,'output'))


@pytest.mark.asyncio
async def test_eof_flush_and_semantic_cut_keep_all_lineage():
    for threshold in [0.0, 1.0]:
        spec = spec_fixture()
        spec['source']['count'] = 5
        spec['steps'][1]['params'].update(max_window_size=3, threshold=threshold)
        cfg, *_ = settings(spec)
        run = await materialize(spec, settings=cfg)
        result = await run.execute()
        assert result['status'] == 'completed'
        windows = events(result,'output')
        assert [e['data']['value']['reason'] for e in windows] == (['size','eof'] if threshold==0 else ['semantic']*4+['eof'])
        assert [key for e in windows for key in e['lineage']['input_ids']] == [r['input_id'] for r in run.rows]


@pytest.mark.asyncio
@pytest.mark.parametrize('template', ['No placeholders', 'Relevant to {unknown}?', 'Relevant to {country.name}?',
    'Relevant to {country!r}?', 'Relevant to {country:>10}?', '{{country}}', '', 42])
async def test_invalid_generated_template_is_visible_before_any_source_arrival(template):
    spec = spec_fixture()
    cfg, _, calls, writers, clients = settings(spec, template=template)
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result['status'] == 'failed' and not events(result,'article') and not calls
    assert events(result,'template_result')[-1]['data']['error_code'] == 'reference_template_failed'
    assert result['events'][-1]['data']['inference_errors'] == 1
    assert all(c._http_client.is_closed for c in writers+clients)


@pytest.mark.asyncio
@pytest.mark.parametrize('fail', ['route', 'rank', 'boundary', 'later_rank'])
async def test_model_errors_never_become_rejection_or_zero_ranked_results(fail):
    spec = spec_fixture()
    cfg, *_ = settings(spec, fail=fail)
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result['status'] == 'failed'
    assert len(events(result,'output')) == (1 if fail=='later_rank' else 0)
    assert any(e['data']['outcome']=='error' for e in events(result,'decision'))
    assert result['events'][-1]['data']['inference_errors'] >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['template','route','rank'])
async def test_cancel_closes_owned_clients_and_retains_trace(phase):
    active = asyncio.Event()
    spec = spec_fixture()
    cfg, _, _, writers, clients = settings(spec, template_block=active if phase=='template' else None,
                                          block=(phase, active) if phase!='template' else None)
    run = await materialize(spec, settings=cfg)
    task = asyncio.create_task(run.execute())
    await asyncio.wait_for(active.wait(), 8)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert run.trace.events[-1]['type']=='cancelled'
    assert any(e['data'].get('outcome')=='cancelled' for e in run.trace.events)
    assert all(c._http_client.is_closed for c in writers+clients)
    if phase=='rank': assert run.bindings['rank'].active_selectors == []
    assert all(getattr(op, '_task', None) is None or op._task.done() for op in run.nodes.values())


@pytest.mark.parametrize('change', ['missing','unused','type','extra','duplicate','capacity','remove','order',
    'future','template_backend','intent_duplicate','unknown_placeholder_config','unbounded','wrong_route','unsupported_chain'])
def test_reject_invalid_reference_and_execution_contracts_before_allocation(change):
    spec = spec_fixture()
    ref = spec['references']
    if change=='missing': spec.pop('references')
    elif change=='unused': spec['steps'] = [example('w2e_filter')['steps'][0]]
    elif change=='type': ref['rows'][0]['value']['country'] = True
    elif change=='extra': ref['rows'][0]['value']['extra'] = 'extra'
    elif change=='duplicate': ref['rows'].append(deepcopy(ref['rows'][0]))
    elif change=='capacity': ref['max_rows'] = 1
    elif change=='remove': ref['changes'] = [{'op':'remove','before_input':0,'entity_id':'missing'}]
    elif change=='order': ref['changes'].reverse()
    elif change=='future': ref['changes'][0]['before_input']=spec['source']['count']
    elif change=='template_backend': spec['steps'][0]['params']['intents'][0]['template_model']='boundary'
    elif change=='intent_duplicate': spec['steps'][0]['params']['intents'] *= 2
    elif change=='unknown_placeholder_config': spec['steps'][0]['params']['template']='Static question'
    elif change=='unbounded': spec['steps'][1]['params'].pop('max_window_size')
    elif change=='wrong_route': spec['steps'][-1]['params']['route_step']='missing'
    elif change=='unsupported_chain': spec['steps'] = [spec['steps'][1],spec['steps'][0]]
    with pytest.raises(ValidationError): executable_plan(spec)


@pytest.mark.asyncio
async def test_api_readiness_receipt_snapshot_sse_and_per_step_accounting():
    spec = spec_fixture()
    cfg, *_ = settings(spec)
    async with client(cfg) as (http, manager):
        cfg.generative_url = None
        unavailable = await validate(http,spec)
        assert not unavailable['can_run']
        cfg.generative_url = 'http://generation.fixture/v1'
        receipt = await validate(http,spec)
        edited = deepcopy(spec); edited['references']['rows'][0]['value']['country']='France'
        response = await http.post('/api/runs',json={'validation_id':receipt['validation_id'],'spec':edited})
        assert response.status_code == 409
        created = await start(http,spec,receipt)
        await manager.runs[created['run_id']].task
        snapshot = (await http.get(f"/api/runs/{created['run_id']}")).json()
        assert snapshot['status']=='completed' and snapshot['counts']['windows']==2
        assert not snapshot['errors']
        assert snapshot['steps']['route']['event_types']['template_result']==1
        assert snapshot['steps']['rank']['event_types']['retrieval_result']==2
        response = await http.get(f"/api/runs/{created['run_id']}/events?after=4")
        streamed = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        assert streamed == snapshot['events'][4:]


@pytest.mark.asyncio
async def test_multiple_intents_generate_once_per_schema_and_keep_separate_routes():
    spec = spec_fixture(standalone=True)
    spec['steps'][0]['params']['intents'].append({'id':'travel', 'instruction':'Find travel news.', 'template_model':'writer'})
    cfg, generation, *_ = settings(spec)
    result = await (await materialize(spec,settings=cfg)).execute()
    assert result['status']=='completed' and len(generation)==2
    assert len(events(result,'reference_routes')[0]['data']['matches'])==4
    instances = events(result,'reference_change')[0]['data']['instances']
    assert {entry['intent_id'] for entry in instances}=={'developments','travel'}


@pytest.mark.asyncio
@pytest.mark.parametrize('options', [{'fail':True}, {'identity':'wrong-checkpoint'}])
async def test_template_provider_and_identity_failure_precede_source_emission(options):
    spec = spec_fixture()
    cfg, generation, clients = settings_fixture(spec, output={'template':'Relevant to {country}?'}, **options)
    result = await (await materialize(spec,settings=cfg)).execute()
    assert result['status']=='failed' and not events(result,'article')
    assert all(c._http_client.is_closed for c in clients)
    if 'identity' in options:
        assert not generation
    else:
        assert events(result,'template_result')[-1]['data']['outcome']=='error'


@pytest.mark.asyncio
@pytest.mark.parametrize('invalid', ['cardinality','nonfinite','boolean'])
async def test_invalid_decisions_are_observable_and_never_emit_routes(invalid):
    from dataclasses import replace
    spec = spec_fixture()
    cfg, *_ = settings(spec)
    original = cfg.client_factory
    async def factory():
        provider = await original()
        decide = provider.decide_batch
        async def broken(*args, **kwargs):
            result = await decide(*args,**kwargs)
            if invalid=='cardinality': return []
            return [replace(d, probability=True if invalid=='boolean' else float('nan')) for d in result]
        provider.decide_batch = broken
        return provider
    cfg.client_factory = factory
    result = await (await materialize(spec,settings=cfg)).execute()
    assert result['status']=='failed' and not events(result,'output')
    assert events(result,'reference_routes')[-1]['data']['outcome']=='error'
    assert events(result,'decision')[-1]['data']['outcome']=='error'
    assert result['events'][-1]['data']['inference_errors'] >= 1
