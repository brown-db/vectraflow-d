"""Native llama.cpp-shaped decisions, explicit provenance policy and NAS preflight."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys

import httpx
import pytest
from pydantic import ValidationError

from vectraflow.pipeline.spec import PipelineSpec, executable_plan
from vectraflow.pipeline.runtime import materialize
from vectraflow.pipeline.doctor import check_configuration
from vectraflow.model.jev import create_jev_client
from vectraflow.watchlist.engine import Settings
from tests.test_pipeline_contract import example
from tests.test_studio_api import client, start

MODEL = 'ggml-org/Kev-4B-GGUF:Q4_K_M'
SECRET = 'fixture-secret-never-print'


def configuration():
    spec=example()
    spec['source'].update(count=3,arrival_rate=100.0)
    spec['models']['decision']={'backend':'jev','model':MODEL,'verification':'model_identity'}
    return spec


def llama_settings(*, listed=MODEL, reply=MODEL, status=200, truncated=False, run=None):
    calls, clients=[],[]
    async def factory():
        client=create_jev_client(MODEL,'http://private-fixture.invalid',api_key=SECRET)
        await client._http_client.aclose()
        def endpoint(request):
            calls.append((request.method,request.url.path))
            assert request.headers['Authorization']==f'Bearer {SECRET}'
            if request.method=='GET':
                if status!=200:
                    return httpx.Response(status,text=f'private upstream error {SECRET}')
                card={'id':listed,'object':'model','owned_by':'llamacpp'}
                if run is not None:card['run']=run
                return httpx.Response(200,json={'object':'list','data':[card]})
            payload=json.loads(request.content)
            assert payload['model']==MODEL
            # Shape matches the supplied NAS response; no chat completion parsing.
            return httpx.Response(200,json={'model':reply,'answers':{'q':{'type':'noul','noul':0.9444573825144957}},'usage':{'input_tokens':142,'output_tokens':0},'truncated':truncated})
        client._http_client=httpx.AsyncClient(transport=httpx.MockTransport(endpoint),headers={'Authorization':f'Bearer {SECRET}'})
        clients.append(client)
        return client
    return Settings(jev_url='http://private-fixture.invalid',jev_api_key=SECRET,client_factory=factory,max_run_s=10),calls,clients


def test_model_identity_is_explicit_and_does_not_weaken_checkpoint_defaults():
    spec=configuration()
    assert PipelineSpec.model_validate(spec).models['decision'].verification=='model_identity'
    for changes in [{'verification':None},{'verification':'checkpoint'},
                    {'checkpoint':'some-pin'}, {'verification':'off'}]:
        bad=deepcopy(spec);bad['models']['decision'].update(changes)
        with pytest.raises(ValidationError):executable_plan(bad)
    pinned=deepcopy(spec)
    pinned['models']['decision'].update(verification='checkpoint',checkpoint='a-real-pin')
    assert PipelineSpec.model_validate(pinned).models['decision'].checkpoint=='a-real-pin'
    for backend,model in [('fake','development-fake'),('generative','qwen'),('embedding','e5')]:
        bad=deepcopy(spec);bad['models']['decision'].update(backend=backend,model=model)
        with pytest.raises(ValidationError):executable_plan(bad)


@pytest.mark.asyncio
async def test_llamacpp_systemone_executes_without_fabricating_checkpoint_attestation():
    cfg,calls,clients=llama_settings()
    async with client(cfg) as (http,manager):
        created=await start(http,configuration())
        await manager.active.task
        snapshot=(await http.get(f'/api/runs/{created["run_id"]}')).json()
        assert snapshot['status']=='completed' and snapshot['counts']['arrivals']==3
        assert snapshot['counts']['decisions']==3 and snapshot['counts']['inference_errors']==0
        assert snapshot['watchlists']['cuba_watch']['cuba-us']['items']
        model=snapshot['provenance']['models']['decision']
        assert model['execution']=='live' and model['model']==MODEL
        assert model['model_identity_verified'] is True
        assert model['checkpoint_verified'] is False and model['checkpoint'] is None
        assert model['verification']=='model_identity'
        assert snapshot['provenance']['synthetic_decisions'] is False
        assert calls[0]==('GET','/v1/models')
        assert calls.count(('POST','/v1/systemone'))==3
        assert SECRET not in json.dumps(snapshot) and cfg.jev_url not in json.dumps(snapshot)
    assert all(c._http_client.is_closed for c in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize('failure',['metadata','reply','truncated','pin'])
async def test_incompatible_identity_or_pin_or_truncated_state_still_fails(failure):
    spec=configuration()
    cfg,calls,_=llama_settings(listed='different' if failure=='metadata' else MODEL,
                              reply='different' if failure=='reply' else MODEL,
                              truncated=failure=='truncated')
    if failure=='pin':
        spec['models']['decision'].update(verification='checkpoint',checkpoint='required-pin')
    run=await materialize(spec,settings=cfg)
    result=await run.execute()
    assert result['status']=='failed'
    if failure in {'metadata','pin'}:
        assert result['snapshot']['counts']['arrivals']==0
        assert not any(method=='POST' for method,_ in calls)
    else:
        assert result['snapshot']['counts']['inference_errors']>0
        assert not result['snapshot']['watchlists']


@pytest.mark.asyncio
async def test_check_reuses_runtime_metadata_without_polling_feed_or_scoring(tmp_path,monkeypatch):
    spec=configuration()
    spec['source']={'id':'rss','type':'rss','url':'http://unreachable-feed.invalid/rss'}
    path=tmp_path/'pipeline.json';path.write_text(json.dumps(spec))
    cfg,calls,clients=llama_settings()
    from vectraflow.pipeline import runtime
    real=runtime.materialize
    captured=[]
    async def observe(*args,**kwargs):
        run=await real(*args,**kwargs);captured.append(run);return run
    monkeypatch.setattr(runtime,'materialize',observe)
    result=await check_configuration(path,settings=cfg)
    assert result['ok'] and result['code']=='metadata_checks_passed'
    assert result['inference_requests']==0 and result['source_opened'] is False
    assert result['inference_compatibility']=='not_probed'
    assert result['models']['decision']['checkpoint_verified'] is False
    assert calls==[('GET','/v1/models')]
    assert captured[0].trace.events==[] and not captured[0].used
    assert captured[0].nodes['rss'].records.client.is_closed
    assert all(c._http_client.is_closed for c in clients)
    assert SECRET not in json.dumps(result) and cfg.jev_url not in json.dumps(result)


@pytest.mark.asyncio
@pytest.mark.parametrize('status',[401,404,500])
async def test_check_sanitizes_provider_failures_and_cleans_clients(tmp_path,status):
    path=tmp_path/'pipeline.json';path.write_text(json.dumps(configuration()))
    cfg,_,clients=llama_settings(status=status)
    result=await check_configuration(path,settings=cfg)
    assert not result['ok'] and result['code']=='model_verification_failed'
    assert SECRET not in json.dumps(result) and cfg.jev_url not in json.dumps(result)
    assert all(c._http_client.is_closed for c in clients)


@pytest.mark.asyncio
async def test_check_validation_and_missing_endpoint_do_not_make_requests(tmp_path):
    path=tmp_path/'pipeline.json'
    assert (await check_configuration(path))['code']=='configuration_unreadable'
    path.write_text('{bad')
    assert (await check_configuration(path))['code']=='invalid_pipeline'
    path.write_text(json.dumps(configuration()))
    result=await check_configuration(path,settings=Settings())
    assert result['code']=='backend_not_configured'
    assert result['missing']==[{'profile':'decision','backend':'jev','variable':'WATCHLIST_JEV_URL'}]


@pytest.mark.asyncio
async def test_missing_runtime_dependency_is_actionable_and_does_not_download(tmp_path,monkeypatch):
    import builtins
    path=tmp_path/'pipeline.json';path.write_text(json.dumps(configuration()))
    original=builtins.__import__
    def missing(name,*args,**kwargs):
        if name=='runtime':
            raise ModuleNotFoundError('Missing runtime package',name='torch')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',missing)
    cfg,_,_=llama_settings()
    result=await check_configuration(path,settings=cfg)
    assert result['code']=='runtime_dependency_missing' and result['module']=='torch'


@pytest.mark.parametrize('ok',[False,True])
def test_studio_check_cli_exit_status_and_structured_output(monkeypatch,capsys,ok):
    from vectraflow.pipeline import studio,doctor
    async def check(path):
        assert path=='pipeline.json'
        return {'ok':ok,'code':'metadata_checks_passed' if ok else 'backend_not_configured'}
    monkeypatch.setattr(doctor,'check_configuration',check)
    monkeypatch.setattr(sys,'argv',['studio','--check','pipeline.json'])
    with pytest.raises(SystemExit) as exc:studio.main()
    assert exc.value.code==(0 if ok else 1)
    assert json.loads(capsys.readouterr().out)['ok'] is ok


def test_nas_research_config_is_a_bounded_existing_composition():
    path=Path(__file__).resolve().parents[1]/'examples/pipelines/arxiv_research_llamacpp.json'
    spec=PipelineSpec.model_validate_json(path.read_text())
    assert spec.models['decision'].model==MODEL and spec.models['decision'].verification=='model_identity'
    assert spec.source.max_duration_s==60 and spec.source.initial_max_records==20
    assert [step.op for step in spec.steps]==['sem_filter','sem_topk']
