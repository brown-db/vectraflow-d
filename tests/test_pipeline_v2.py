"""Public naming, explicit conversion and preservation of existing execution modes."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from vectraflow.pipeline.__main__ import main
from vectraflow.pipeline.migrate import convert_v1
from vectraflow.pipeline.recording import recording
from vectraflow.pipeline.runtime import materialize
from vectraflow.pipeline.spec import PipelineSpec, executable_plan
from tests.test_pipeline_contract import example, endpoint_settings, events

ROOT = Path(__file__).resolve().parents[1]
@pytest.mark.parametrize('profile', ['w2e_filter', 'w2e_watchlist', 'mide_windows', 'w2e_retrieval'])
def test_convert_authored_legacy_profiles_without_mutating_inputs(profile):
    # Build a legacy authoring shape from content-free configurations. No private
    # recordings or model outputs are copied into this fixture.
    old = example(profile)
    old['schema_version'] = 'pipeline.v1'
    for step in old['steps']:
        params = step['params']
        scope = params.pop('scope', None)
        if scope == 'closed_window': params.pop('publication', None)
        if step['op'] == 'sem_filter': step['op'] = 'cts_filter'
        elif step['op'] == 'cts_filter': step['op'] = 'cts_route'
        elif step['op'] == 'cts_topk': step['op'] = 'cts_window_topk'
        elif scope == 'landmark': step['op'] = 'cts_topk'
        elif scope == 'closed_window': params.pop('publication', None)
    raw = json.dumps(old, sort_keys=True)
    converted = convert_v1(old)
    assert json.dumps(old, sort_keys=True) == raw
    assert converted['schema_version'] == 'pipeline.v2'
    assert converted == example(profile)
    with pytest.raises(ValueError, match='authoring'):
        convert_v1({'schema_version':'pipeline.recording.v1','snapshot':{'plan':{'spec':old}}})


def test_arxiv_conversion_is_explicit_and_retains_questions_and_model(capsys, tmp_path):
    source = ROOT / 'docs/evidence/arxiv_soak/pipeline.json'
    old = json.loads(source.read_text())
    with pytest.raises(ValidationError, match='convert-v1'):
        PipelineSpec.model_validate(old)
    assert main(['convert-v1', str(source)]) == 0
    converted = json.loads(capsys.readouterr().out)
    assert [s['op'] for s in converted['steps']] == ['sem_filter', 'sem_topk']
    assert converted['steps'][1]['params']['scope'] == 'landmark'
    assert converted['steps'][1]['params']['publication'] == 'incremental_state'
    assert converted['steps'][1]['params']['questions'] == old['steps'][1]['params']['questions']
    assert converted['references'] is None and converted['models'] == old['models']
    invalid = tmp_path / 'invalid.json'
    invalid.write_text(json.dumps({'schema_version':'pipeline.v1','events':[]}))
    assert main(['convert-v1', str(invalid)]) == 2
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('change', ['missing_scope', 'wrong_publication', 'closed_without_window',
                                   'landmark_after_window', 'legacy_name', 'reference_as_fixed',
                                   'static_groups', 'jev_groups'])
def test_invalid_v2_contracts_fail_before_runtime(change):
    spec = example()
    step = spec['steps'][0]
    if change == 'missing_scope': del step['params']['scope']
    elif change == 'wrong_publication': step['params']['publication'] = 'window_close'
    elif change == 'closed_without_window':
        spec['steps'] = example('mide_windows')['steps'][1:]
    elif change == 'landmark_after_window':
        spec['steps'].insert(0, example('mide_windows')['steps'][0])
    elif change == 'legacy_name': step['op'] = 'cts_window_topk'
    elif change == 'reference_as_fixed':
        spec = example('w2e_filter'); spec['steps'][0]['op'] = 'cts_filter'
    elif change in {'static_groups', 'jev_groups'}:
        spec = example('w2e_groups')
        if change == 'static_groups': spec['steps'][0]['params'].update(variant='static_jev', values=['A','B'])
        else: spec['models'][spec['steps'][0]['model']] = {'backend':'jev', 'model':'decision', 'checkpoint':'pinned'}
    with pytest.raises(ValidationError):
        PipelineSpec.model_validate(spec)


@pytest.mark.asyncio
async def test_landmark_ties_and_publication_keep_original_heap_behavior():
    spec = example()
    spec['steps'][0]['params'].update(k=1, eligibility_threshold=.5)
    cfg, calls = endpoint_settings(spec, scores=[.4,.7,.7,.6,.3,.7])
    run = await materialize(spec, settings=cfg)
    plan = run.plan['steps'][0]
    assert plan['window_scope'] == 'landmark' and plan['publication'] == 'incremental_state'
    assert plan['binding']['implementation'] == 'CtsJevTopKOp'
    result = await run.execute()
    assert result['status'] == 'completed'
    updates = events(result, 'ranking_update')
    assert len(updates) == 1 and updates[0]['data']['trigger_article_id'] == run.rows[1]['id']
    assert updates[0]['data']['before_source_eof']
    assert result['watchlist']['watchlists']['cuba-us']['items'][0]['article_id'] == run.rows[1]['id']
    assert len(calls) == 6


@pytest.mark.asyncio
async def test_closed_window_ties_have_later_arrival_first_without_eligibility_cutoff():
    spec = example('mide_windows')
    spec['steps'][0]['params']['max_window_size'] = 3
    spec['steps'][1]['params']['k'] = 1
    cfg, _ = endpoint_settings(spec, scores=[.1]*6)
    run = await materialize(spec, settings=cfg)
    plan = run.plan['steps'][1]
    assert plan['window_scope'] == 'closed_window' and plan['publication'] == 'window_close'
    assert plan['binding']['implementation'] == 'JevTopKWindowFunction'
    result = await run.execute()
    assert result['status'] == 'completed'
    assert [e['data']['selected'][0]['input_id'] for e in events(result, 'window')] == [
        run.rows[2]['id'], run.rows[5]['id']]
    assert not events(result, 'ranking_update')


def test_all_current_examples_and_scope_specific_plan_contracts():
    for path in (ROOT / 'examples/pipelines').glob('*.json'):
        spec = json.loads(path.read_text())
        assert spec['schema_version'] == 'pipeline.v2'
        executable_plan(spec)
    landmark = executable_plan(example())['steps'][0]
    closed = executable_plan(example('mide_windows'))['steps'][1]
    assert landmark['input_type'] == 'article.v1' and landmark['output_type'] == 'ranking_progress.v1'
    assert closed['input_type'] == 'window.v1' and closed['output_type'] == 'window_selection.v1'
