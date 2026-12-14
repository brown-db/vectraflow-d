"""Finite semantic join through real two-input graph and fixture HTTP embeddings."""

import asyncio
from copy import deepcopy
import json
import math

import httpx
import pytest
from pydantic import ValidationError

from vectraflow.op.join import BatchJoinOp
from vectraflow.op.embeddings_op.embedding_join import EmbeddingBatchJoinImpl
from vectraflow.pipeline.join_events import JoinEmbeddingClient
from vectraflow.pipeline.runtime import materialize, load_source
from vectraflow.pipeline.spec import executable_plan, PipelineSpec
from vectraflow.watchlist.engine import Settings
from tests.test_pipeline_contract import example, events
from tests.test_studio_api import client, validate, start


def spec_fixture():
    spec = example('w2e_mide_join')
    spec['source'].update(count=3,arrival_rate=50.0)
    spec['right_source'].update(count=3,arrival_rate=50.0)
    spec['models']['encoder'].update(model='fixture-encoder',checkpoint='encoder-revision')
    spec['steps'][0]['params'].update(top_k_per_left=None)
    return spec


def settings(spec, *, fault=None, vectors=None, identity='encoder-revision', block=None, reverse_order=False):
    calls, clients = [], []
    left_batches = math.ceil(spec['source']['count']/32)
    defaults = {'left':[[1.,0.],[0.,1.],[-1.,0.]], 'right':[[1.,0.],[.8,.6],[0.,1.]]}
    vectors = defaults if vectors is None else vectors
    async def factory(profile):
        number = 0
        async def endpoint(request):
            nonlocal number
            if request.method == 'GET':
                data=[{'id':profile.model,'checkpoint':identity}]
                if fault=='duplicate_model': data *= 2
                return httpx.Response(200,json={'data':data})
            body=json.loads(request.content)
            side='left' if number < left_batches else 'right'
            offset=(number if side=='left' else number-left_batches)*32
            number += 1
            calls.append({'side':side,'body':body})
            if block:
                block.set()
                await asyncio.Event().wait()
            if fault in {'http',side}:
                return httpx.Response(503)
            points=[vectors[side][i] if i<len(vectors[side]) else [1.,0.] for i in range(offset,offset+len(body['input']))]
            if fault=='zero': points[0]=[0.,0.]
            elif fault=='nan': points[0]=[float('nan'),0.]
            elif fault=='ragged': points[-1]=[1.,0.,1.]
            elif fault=='dimension' and side=='right': points=[[1.,0.,0.] for _ in points]
            elif fault=='cardinality': points=points[:-1]
            elif fault=='empty': points=[[] for _ in points]
            data=[{'object':'embedding','index':i,'embedding':p} for i,p in enumerate(points)]
            if reverse_order: data.reverse()
            payload={'object':'list','model':profile.model,'data':data,'usage':{'prompt_tokens':1,'total_tokens':1}}
            return httpx.Response(200,content=json.dumps(payload),headers={'content-type':'application/json'})
        http=httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
        provider=JoinEmbeddingClient(profile.model,'http://embedding.fixture/v1',3,http_client=http)
        clients.append(provider)
        return provider
    return Settings(embedding_url='http://embedding.fixture/v1',embedding_client_factory=factory,max_run_s=15),calls,clients


@pytest.mark.asyncio
async def test_two_source_maintained_join_one_to_many_projection_lineage_and_reset():
    spec=spec_fixture()
    for _ in range(2):
        cfg,calls,clients=settings(spec)
        run=await materialize(spec,settings=cfg)
        op=run.bindings['related']
        assert isinstance(op,BatchJoinOp) and isinstance(op.join_impl,EmbeddingBatchJoinImpl)
        assert op.left_table.get_dataframe().empty and op.right_table.get_dataframe().empty
        assert len(run.graph.nodes)==4
        assert run.graph.input_counts[op]==2
        assert run.plan['logical_edges']==run.plan['runtime_edges']==[['news','related'],['posts','related'],['related','results']]
        result=await run.execute()
        assert result['status']=='completed'
        outputs=events(result,'output')
        assert len(outputs)==3 and len(calls)==2
        assert [(o['data']['value']['left']['index'],o['data']['value']['right']['index']) for o in outputs]==[(0,0),(0,1),(1,2)]
        for o in outputs:
            value=o['data']['value']
            left,right=value['left'],value['right']
            assert o['data']['kind']=='joined_pair'
            assert left['source_id']=='news' and right['source_id']=='posts'
            assert left['input_id'].startswith('news:') and right['input_id'].startswith('posts:')
            assert o['lineage']=={'input_ids':[left['input_id'],right['input_id']],
                                 'left_input_ids':[left['input_id']],'right_input_ids':[right['input_id']],
                                 'producer_step_id':'related'}
            assert isinstance(value['similarity'],float)
            assert all(t>=0 for t in o['timing']['arrival_to_emission_s'])
            assert value['left']['text']==run.rows[left['index']]['text']
        summary=events(result,'join_result')[0]
        assert summary['data']['pair_count']==3 and summary['data']['after_both_source_eof']
        assert summary['seq']>max(e['seq'] for e in events(result,'article'))
        assert len(summary['lineage']['left_input_ids'])==len(summary['lineage']['right_input_ids'])==3
        assert all(isinstance(e['timing']['processing_s'],float) for e in events(result,'embedding_batch'))
        assert calls[0]['body']['input']==[r['text'] for r in load_source(PipelineSpec.model_validate(spec).source)]
        assert op.left_table.get_dataframe().empty and op.right_table.get_dataframe().empty
        assert op.join_impl._similarity_matrix is None and not op.join_impl.observer.contexts
        assert len(op.join_impl.seen_left)==len(op.join_impl.seen_right)==3
        assert all(c._http_client.is_closed for c in clients)
        provenance=events(result,'run_started')[0]['data']['models']['encoder']
        assert provenance['checkpoint_verified'] and provenance['input_truncation'] is False
        assert 'embedding.fixture' not in json.dumps(result) and '_arrival_monotonic' not in json.dumps(result)


@pytest.mark.asyncio
async def test_threshold_inclusive_top_k_and_stable_ties():
    spec=spec_fixture()
    spec['steps'][0]['params'].update(similarity_threshold=.8)
    cfg,_,_=settings(spec)
    result=await (await materialize(spec,settings=cfg)).execute()
    assert result['status']=='completed' and len(events(result,'output'))==3
    assert events(result,'output')[1]['data']['value']['similarity']==pytest.approx(.8)
    spec['steps'][0]['params']['top_k_per_left']=1
    cfg,_,_=settings(spec,vectors={'left':[[1.,0.]]*3,'right':[[1.,0.]]*3})
    result=await (await materialize(spec,settings=cfg)).execute()
    assert result['status']=='completed'
    assert [e['data']['value']['right']['index'] for e in events(result,'output')]==[0]*3


@pytest.mark.asyncio
async def test_overlap_of_source_slices_keeps_identities_distinct():
    spec=spec_fixture()
    spec['right_source']['dataset']='w2e_cuba'
    cfg,_,_=settings(spec)
    result=await (await materialize(spec,settings=cfg)).execute()
    assert result['status']=='completed' and len(events(result,'article'))==6
    pair=events(result,'output')[0]['data']['value']
    assert pair['left']['original_id']==pair['right']['original_id']
    assert pair['left']['id']!=pair['right']['id']
    assert pair['left']['text']==pair['right']['text']


@pytest.mark.asyncio
@pytest.mark.parametrize('empty_side',['left','right','both'])
async def test_empty_sides_complete_without_embedding_or_pairs(empty_side):
    spec=spec_fixture()
    if empty_side in {'left','both'}: spec['source']['count']=0
    if empty_side in {'right','both'}: spec['right_source']['count']=0
    cfg,calls,clients=settings(spec)
    result=await (await materialize(spec,settings=cfg)).execute()
    assert result['status']=='completed' and not calls and not events(result,'output')
    assert events(result,'join_result')[0]['data']['pair_count']==0
    assert all(c._http_client.is_closed for c in clients)


@pytest.mark.asyncio
async def test_no_match_is_successful_with_complete_summary():
    spec=spec_fixture()
    cfg,_,_=settings(spec,vectors={'left':[[1.,0.]]*3,'right':[[-1.,0.]]*3})
    result=await (await materialize(spec,settings=cfg)).execute()
    assert result['status']=='completed' and not events(result,'output')
    assert events(result,'join_result')[0]['data']['pair_count']==0


@pytest.mark.asyncio
async def test_batched_embeddings_and_bounded_matrix_are_owned_by_maintained_impl(monkeypatch):
    spec=spec_fixture();spec['source']['count']=33;spec['right_source']['count']=1
    spec['steps'][0]['params']['top_k_per_left']=1
    finalize=EmbeddingBatchJoinImpl.finalize
    async def observe(impl,left,right):
        result=await finalize(impl,left,right)
        assert impl._similarity_matrix.shape==(33,1)
        return result
    monkeypatch.setattr(EmbeddingBatchJoinImpl,'finalize',observe)
    cfg,calls,_=settings(spec)
    result=await (await materialize(spec,settings=cfg)).execute()
    assert result['status']=='completed'
    assert [len(c['body']['input']) for c in calls]==[32,1,1]


@pytest.mark.asyncio
@pytest.mark.parametrize('fault',['http','right','zero','nan','ragged','dimension','cardinality','empty'])
async def test_embedding_failure_never_becomes_empty_success_or_partial_pairs(fault):
    spec=spec_fixture();cfg,_,clients=settings(spec,fault=fault)
    run=await materialize(spec,settings=cfg)
    result=await run.execute()
    assert result['status']=='failed' and not events(result,'output')
    assert events(result,'join_result')[-1]['data']['outcome']=='error'
    assert result['events'][-1]['data']['inference_errors']==1
    assert run.bindings['related'].error is not None
    assert run.bindings['related'].left_table.get_dataframe().empty
    assert run.bindings['related'].join_impl._similarity_matrix is None
    assert all(c._http_client.is_closed for c in clients)
    assert 'embedding.fixture' not in json.dumps(result)


@pytest.mark.asyncio
async def test_embedding_order_and_model_identity_fail_explicitly():
    spec=spec_fixture()
    cfg,_,_=settings(spec,reverse_order=True)
    result=await (await materialize(spec,settings=cfg)).execute()
    assert result['status']=='failed' and not events(result,'output')
    for options in [{'identity':'wrong'},{'fault':'duplicate_model'}]:
        cfg,calls,clients=settings(spec,**options)
        result=await (await materialize(spec,settings=cfg)).execute()
        assert result['status']=='failed' and not events(result,'article') and not calls
        assert result['events'][-1]['data']['code']=='embedding_identity_failed'
        assert all(c._http_client.is_closed for c in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize('phase',['waiting','encoding'])
async def test_cancel_during_source_materialization_and_encoding_cleans_owned_state(phase):
    spec=spec_fixture();active=asyncio.Event()
    if phase=='waiting': spec['right_source']['arrival_rate']=.1
    cfg,_,clients=settings(spec,block=active if phase=='encoding' else None)
    def observe(event):
        if phase=='waiting' and event['type']=='article' and event['step_id']=='posts': active.set()
    run=await materialize(spec,settings=cfg,on_event=observe)
    task=asyncio.create_task(run.execute())
    await asyncio.wait_for(active.wait(),8)
    task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert run.trace.events[-1]['type']=='cancelled'
    assert not events({'events':run.trace.events},'output')
    assert events({'events':run.trace.events},'join_result')[-1]['data']['outcome']=='cancelled'
    assert run.bindings['related'].left_table.get_dataframe().empty
    assert run.bindings['related'].right_table.get_dataframe().empty
    assert run.bindings['related'].join_impl._similarity_matrix is None
    assert all(c._http_client.is_closed for c in clients)
    assert all(getattr(op,'_task',None) is None or op._task.done() for op in run.nodes.values())


@pytest.mark.parametrize('change',['right_missing','source_duplicate','future_field','duplicate_key','unequal_keys',
    'backend','mode','threshold','top_k','bound','unknown','chain','references','empty_nonjoin'])
def test_reject_unsupported_two_source_contracts(change):
    spec=spec_fixture();params=spec['steps'][0]['params']
    if change=='right_missing': spec.pop('right_source')
    elif change=='source_duplicate': spec['right_source']['id']=spec['source']['id']
    elif change=='future_field': params['left_on']=['missing']
    elif change=='duplicate_key': params.update(left_on=['text','text'],right_on=['text','published_at'])
    elif change=='unequal_keys': params['left_on']=['text','published_at']
    elif change=='backend': spec['models']['encoder']={'backend':'fake','model':'development-fake'}
    elif change=='mode': params['mode']='streaming'
    elif change=='threshold': params['similarity_threshold']=1.1
    elif change=='top_k': params['top_k_per_left']=0
    elif change=='bound': spec['right_source']['count']=65
    elif change=='unknown': params['endpoint']='http://private.invalid'
    elif change=='chain': spec['steps'].append(deepcopy(spec['steps'][0]))
    elif change=='references': spec['references']={'id':'refs','fields':{'x':'str'},'max_rows':1,'rows':[]}
    elif change=='empty_nonjoin': spec=example();spec['source']['count']=0
    with pytest.raises(ValidationError): executable_plan(spec)


@pytest.mark.asyncio
async def test_api_two_source_receipt_readiness_snapshots_and_sse():
    spec=spec_fixture();cfg,_,_=settings(spec)
    async with client(cfg) as (http,manager):
        cfg.embedding_url=None
        receipt=await validate(http,spec)
        assert receipt['can_run'] is False and 'embedding' in receipt['reason']
        rejected=await http.post('/api/runs',json={'validation_id':receipt['validation_id'],'spec':spec})
        assert rejected.status_code==422 and not manager.runs
        cfg.embedding_url='http://embedding.fixture/v1'
        receipt=await validate(http,spec)
        assert receipt['can_run'] and receipt['plan']['steps'][0]['binding']['inputs']=={'left':'news','right':'posts'}
        changed=deepcopy(spec);changed['right_source']['offset']=1
        stale=await http.post('/api/runs',json={'validation_id':receipt['validation_id'],'spec':changed})
        assert stale.status_code==409
        created=await start(http,spec,receipt)
        await manager.runs[created['run_id']].task
        snapshot=(await http.get(f"/api/runs/{created['run_id']}")).json()
        assert snapshot['status']=='completed' and snapshot['counts']['arrivals']==6
        assert set(snapshot['steps'])=={'news','posts','related','results'}
        assert snapshot['steps']['related']['event_types']['join_result']==1
        assert snapshot['counts']['inference_errors']==0
        response=await http.get(f"/api/runs/{created['run_id']}/events?after=4")
        streamed=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        assert streamed==snapshot['events'][4:]
        invalid=deepcopy(spec);invalid['right_source']['offset']=1000000
        response=await http.post('/api/validate',json={'spec':invalid})
        assert response.status_code==422 and response.json()['detail']['code']=='invalid_source'


@pytest.mark.asyncio
async def test_long_inputs_are_sent_whole_without_tokenizer_or_fallback(monkeypatch):
    from vectraflow.pipeline import runtime
    from vectraflow.model.embeddings import VLLMEmbedding
    loader=runtime.load_source
    def long_source(source):
        return [{**r,'text':r['text']+' full input '*1000} for r in loader(source)]
    def no_tokenizer(_):
        raise AssertionError('strict join must not load a tokenizer')
    monkeypatch.setattr(runtime,'load_source',long_source)
    monkeypatch.setattr(VLLMEmbedding,'_get_tokenizer',no_tokenizer)
    spec=spec_fixture();cfg,calls,_=settings(spec)
    result=await (await materialize(spec,settings=cfg)).execute()
    assert result['status']=='completed'
    assert calls[0]['body']['input']==[r['text'] for r in long_source(PipelineSpec.model_validate(spec).source)]
    assert all(len(text)>10000 for text in calls[0]['body']['input'])
