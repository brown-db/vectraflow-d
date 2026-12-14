"""Dynamic grouping through maintained assignment and fixture HTTP generation."""

import asyncio
import json
from copy import deepcopy

import pytest
from pydantic import ValidationError

from vectraflow.op.llm_group_by import LLMGroupByOp
from vectraflow.op.group_by_impl.dynamic_llm_group_by import DynamicLLMGroupByImpl
from vectraflow.pipeline.runtime import materialize
from vectraflow.pipeline.spec import executable_plan
from tests.test_pipeline_contract import events
from tests.test_pipeline_map import spec_fixture as map_spec, settings_fixture, map_step
from tests.test_studio_api import client, validate, start


def spec_fixture():
    spec = map_spec()
    spec['models'].pop('decision')
    spec['steps'] = [{'id': 'topics', 'op': 'sem_group_by', 'model': 'writer', 'params': {
        'instruction': 'Group news by topic.', 'input_fields': ['text'], 'max_groups': 2, 'history_limit': 2}}]
    return spec


def settings(spec, **kwargs):
    if 'output' not in kwargs:
        labels = iter(['Travel', 'Trade', 'Travel', 'Trade', 'Travel', 'Travel'])
        kwargs['output'] = lambda body: {'group_name': next(labels), 'group_description': 'Fixture topic'}
    return settings_fixture(spec, **kwargs)


@pytest.mark.asyncio
async def test_new_reused_groups_bounds_lineage_and_fresh_run():
    spec = spec_fixture()
    for _ in range(2):
        cfg, calls, clients = settings(spec)
        run = await materialize(spec, settings=cfg)
        op = run.bindings['topics']
        assert isinstance(op, LLMGroupByOp) and isinstance(op.group_by_impl, DynamicLLMGroupByImpl)
        assert not op.catalog and not op.existing_groups
        assert op.generator.model is op.group_by_impl.generator.model is clients[0]
        result = await run.execute()
        assert result['status'] == 'completed'
        assignments, outputs = events(result, 'group_assignment'), events(result, 'output')
        assert len(assignments) == len(outputs) == len(calls) == 6
        assert [e['data']['created'] for e in assignments] == [True, True, False, False, False, False]
        assert len(events(result, 'group_catalog')) == 2
        assert [e['data']['value']['group_id'] for e in outputs] == ['topics:group-1', 'topics:group-2', 'topics:group-1', 'topics:group-2', 'topics:group-1', 'topics:group-1']
        assert [g['count'] for g in op.catalog.values()] == [4, 2]
        impl = op.group_by_impl
        assert len(impl._history_tuples) == len(impl._history_group_keys) == len(impl.history_records) == 2
        assert impl.group_evolution == [] and len(impl.existing_groups) == 2
        for output, assignment, row in zip(outputs, assignments, run.rows):
            assert output['lineage'] == {'input_ids': [row['input_id']], 'producer_step_id': 'topics'}
            assert output['data']['kind'] == 'record'
            assert output['data']['value']['text'] == row['text']
            assert '_arrival_monotonic_s' not in output['data']['value']
            assert assignment['timing']['arrival_to_emission_s'] >= assignment['timing']['processing_s'] >= 0
        assert assignments[0]['data']['before_source_eof']
        assert all(c._http_client.is_closed for c in clients)
        prompts = '\n'.join(m['content'] for call in calls for m in call['messages'])
        assert 'Existing groups:' in prompts and 'Travel' in prompts
        assert 'published_at' not in prompts and '_arrival_monotonic_s' not in prompts
        assert 'generation.fixture' not in json.dumps(result)


@pytest.mark.asyncio
async def test_hard_catalog_cap_fails_without_committing_or_evicting():
    spec = spec_fixture()
    spec['steps'][0]['params']['max_groups'] = 1
    cfg, _, _ = settings(spec)
    run = await materialize(spec, settings=cfg)
    result = await run.execute()
    assert result['status'] == 'failed'
    assert len(events(result, 'output')) == 1
    assert len(events(result, 'group_catalog')) == 1
    assert events(result, 'group_assignment')[-1]['data']['error_code'] == 'group_capacity_exceeded'
    assert list(run.bindings['topics'].existing_groups) == ['Travel']
    assert len(run.bindings['topics'].group_by_impl.history_records) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('output', [[], [{'group_name':'a','group_description':'b'}]*2,
    {'group_name':'a'}, {'group_name':1,'group_description':'b'},
    {'group_name':' ','group_description':'b'}, {'group_name':'a','group_description':''},
    {'group_name':'a'*129,'group_description':'b'}, {'group_name':'a','group_description':'b'*2001},
    {'group_name':'a','group_description':'b','extra':1}])
async def test_invalid_assignment_never_creates_unknown_or_catalog(output):
    cfg, _, _ = settings(spec_fixture(), output=output)
    run = await materialize(spec_fixture(), settings=cfg)
    result = await run.execute()
    assert result['status'] == 'failed'
    assert events(result, 'group_assignment')[0]['data']['outcome'] == 'error'
    assert result['events'][-1]['data']['inference_errors'] == 1
    assert not events(result, 'output') and not events(result, 'group_catalog')
    assert not run.bindings['topics'].existing_groups


@pytest.mark.asyncio
async def test_model_failures_and_cancellation_close_owned_resources():
    spec = spec_fixture()
    for options in ({'fail': True}, {'identity': 'wrong'}):
        cfg, calls, clients = settings(spec, **options)
        result = await (await materialize(spec, settings=cfg)).execute()
        assert result['status'] == 'failed' and not events(result, 'output')
        assert all(c._http_client.is_closed for c in clients)
        if 'identity' in options:
            assert not calls and not events(result, 'article')
        else:
            assert events(result, 'group_assignment')[0]['data']['outcome'] == 'error'
    active = asyncio.Event()
    cfg, _, clients = settings(spec, block=active)
    run = await materialize(spec, settings=cfg)
    task = asyncio.create_task(run.execute())
    await asyncio.wait_for(active.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert run.trace.events[-1]['type'] == 'cancelled'
    assert events({'events': run.trace.events}, 'group_assignment')[-1]['data']['outcome'] == 'cancelled'
    assert not run.bindings['topics'].catalog
    assert all(c._http_client.is_closed for c in clients)
    assert all(op._task is None or op._task.done() for op in run.nodes.values())


@pytest.mark.asyncio
async def test_composes_with_typed_map_and_filter():
    spec = spec_fixture()
    decision = map_spec()
    spec['models']['decision'] = decision['models']['decision']
    spec['steps'] = [map_step(outputs={'topic':'str'}), spec['steps'][0], decision['steps'][0]]
    spec['steps'][1]['params']['input_fields'] = ['topic']
    def output(body):
        if 'Group news by topic.' in json.dumps(body):
            return {'group_name':'Travel','group_description':'Fixture topic'}
        return {'topic':'Cuba'}
    cfg, _, _ = settings(spec, output=output)
    run = await materialize(spec, settings=cfg)
    assert run.plan['steps'][1]['input_schema']['topic'] == 'str'
    assert run.plan['steps'][2]['input_schema']['group_id'] == 'str'
    result = await run.execute()
    assert result['status'] == 'completed'
    assert len(events(result, 'group_assignment')) == 6
    assert len(events(result, 'output')) == 3
    assert all(e['data']['value']['group_id'] == 'topics:group-1' for e in events(result, 'output'))


@pytest.mark.parametrize('change', ['fake','missing','duplicate','zero','history','refine','collision','repeat'])
def test_invalid_capability_fields_and_unsupported_behavior(change):
    spec = spec_fixture()
    params = spec['steps'][0]['params']
    if change == 'fake': spec['models']['writer'] = {'backend':'fake','model':'development-fake'}
    elif change == 'missing': params['input_fields'] = ['missing']
    elif change == 'duplicate': params['input_fields'] = ['text','text']
    elif change == 'zero': params['max_groups'] = 0
    elif change == 'history': params['history_limit'] = 0
    elif change == 'refine': params['refinement'] = True
    elif change == 'collision': spec['steps'].insert(0, map_step(outputs={'group_id':'str'}))
    elif change == 'repeat':
        other = deepcopy(spec['steps'][0]); other['id']='other'; spec['steps'].append(other)
    with pytest.raises(ValidationError): executable_plan(spec)


@pytest.mark.asyncio
async def test_api_readiness_plan_snapshot_sse_and_failure_count():
    spec = spec_fixture()
    cfg, _, _ = settings(spec)
    async with client(cfg) as (http, manager):
        cfg.generative_url = None
        assert not (await validate(http, spec))['can_run']
        cfg.generative_url = 'http://generation.fixture/v1'
        receipt = await validate(http, spec)
        assert receipt['can_run']
        assert receipt['plan']['steps'][0]['output_schema']['group_id'] == 'str'
        created = await start(http, spec, receipt)
        await manager.runs[created['run_id']].task
        snapshot = (await http.get(f"/api/runs/{created['run_id']}")).json()
        assert snapshot['status'] == 'completed'
        assert snapshot['steps']['topics']['event_types']['group_assignment'] == 6
        response = await http.get(f"/api/runs/{created['run_id']}/events?after=4")
        streamed = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        assert streamed == snapshot['events'][4:]
    cfg, _, _ = settings(spec, fail=True)
    async with client(cfg) as (http, manager):
        created = await start(http, spec, await validate(http, spec))
        await manager.runs[created['run_id']].task
        assert manager.runs[created['run_id']].snapshot()['counts']['inference_errors'] == 1


@pytest.mark.asyncio
async def test_labeled_fields_can_feed_later_map_and_window_aggregate():
    from tests.test_pipeline_aggregate import spec_fixture as aggregate_spec
    spec = aggregate_spec(count=5, size=2)
    grouping = spec_fixture()['steps'][0]
    mapped = map_step('describe', ['group_id', 'group_name'], {'label': 'str'})
    mapped['params']['instruction'] = 'Copy group identity into a label.'
    spec['steps'] = [grouping, mapped, *spec['steps']]
    spec['steps'][-1]['params']['input_fields'] = ['label']
    def output(body):
        prompt = json.dumps(body)
        if 'Group news by topic.' in prompt:
            return {'group_name': 'Travel', 'group_description': 'Fixture topic'}
        if 'Copy group identity' in prompt:
            assert 'topics:group-1' in prompt
            return {'label': 'Travel'}
        return {'summary': 'Travel stories', 'mixed_topics': False}
    cfg, calls, _ = settings(spec, output=output)
    result = await (await materialize(spec, settings=cfg)).execute()
    assert result['status'] == 'completed'
    assert len(events(result, 'group_assignment')) == len(events(result, 'map_result')) == 5
    assert len(events(result, 'aggregate_result')) == 3 and len(calls) == 13


@pytest.mark.asyncio
async def test_empty_filter_output_does_not_create_a_group():
    spec = spec_fixture()
    base = map_spec()
    spec['models']['decision'] = base['models']['decision']
    filter_step = base['steps'][0]
    filter_step['params']['threshold'] = 1.0
    spec['steps'].insert(0, filter_step)
    cfg, calls, _ = settings(spec)
    run = await materialize(spec, settings=cfg)
    result = await run.execute()
    assert result['status'] == 'completed' and not calls
    assert not events(result, 'output') and not run.bindings['topics'].existing_groups
