"""Browser acceptance for bounded live history and pipeline.v2 disk round trips."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path

from playwright.async_api import async_playwright, expect
from qa import serve, validate, completed
from tests.test_pipeline_contract import EXAMPLES, example
from tests.test_pipeline_sources import feed, spec_for

OUTPUT = Path('.verification/history-config-qa')


async def upload(page, contents, name='pipeline.json'):
    async with page.expect_file_chooser() as chooser:
        await page.locator('#import-config').click()
    await (await chooser.value).set_files(dict(name=name, mimeType='application/json', buffer=contents.encode()))


async def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    async with feed() as (feed_url, _), serve() as (base, manager, _), async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=['--disable-dev-shm-usage','--no-sandbox','--renderer-process-limit=1'])
        page = await browser.new_page(viewport=dict(width=1440,height=1080))
        errors=[]
        page.on('pageerror', lambda e: errors.append(str(e)))
        await page.goto(base)
        await page.wait_for_function("document.documentElement.dataset.ready==='true'")
        await page.locator('[data-author="json"]').click()
        original=await page.locator('#spec').input_value()
        await upload(page, '{broken')
        await expect(page.locator('#config-feedback')).to_contain_text('Malformed')
        assert await page.locator('#spec').input_value()==original
        await upload(page, json.dumps({'schema_version':'pipeline.snapshot.v1','events':[]}))
        await expect(page.locator('#config-feedback')).to_contain_text('Expected a pipeline.v2')
        assert await page.locator('#spec').input_value()==original
        await page.locator('#spec').fill(json.dumps(example('w2e_filter')))
        await validate(page)
        assert await page.locator('#run').is_enabled()
        incoming=example()
        async def decline(dialog):
            await dialog.dismiss()
        page.once('dialog', decline)
        await upload(page,json.dumps(incoming))
        await page.wait_for_function("document.querySelector('#config-file').value===''")
        assert json.loads(await page.locator('#spec').input_value())['steps'][0]['op']=='sem_filter'
        assert await page.locator('#run').is_enabled()  # Cancel import leaves receipt valid.
        async def approve(dialog):
            await dialog.accept()
        page.once('dialog', approve)
        incoming['steps'][0]['params']['k']=0  # Editable but unvalidated.
        await upload(page,json.dumps(incoming))
        await expect(page.locator('#config-feedback')).to_contain_text('Imported')
        assert await page.locator('#run').is_disabled()
        assert 'Awaiting validation' in await page.locator('#plan-status').inner_text()
        await page.locator('[data-author="form"]').click()
        assert await page.locator('[data-field="steps.0.params.k"]').input_value()=='0'
        async with page.expect_download() as dl:
            await page.locator('#export-config').click()
        path=OUTPUT/'unvalidated.json'
        await (await dl.value).save_as(str(path))
        assert json.loads(path.read_text())==incoming
        status,_=await validate(page)
        assert status==422  # Ordinary API validation after import.
        # All maintained source/operator/reference profiles, explicit defaults and
        # future optional fields from the existing schema survive without rewriting.
        cases=[json.loads(path.read_text()) for path in EXAMPLES.glob('*.json')]
        schema=await page.evaluate("fetch('/api/schema').then(r=>r.json())")
        roundtrips=await page.evaluate('''async ({cases,schema})=>{
          const {readConfiguration,writeConfiguration}=await import('./configuration.js');
          return cases.map(d=>readConfiguration(writeConfiguration(JSON.stringify(d),schema),schema));
        }''',dict(cases=cases,schema=schema))
        assert roundtrips==cases
        dangerous=deepcopy(incoming);dangerous['models']['decision']['api_key']='secret-do-not-export'
        bad_url=deepcopy(incoming);bad_url['source']={'id':'news','type':'rss','url':'https://user:secret@feed.invalid/rss'}
        rejected=await page.evaluate('''async ({cases,schema})=>{
          const {writeConfiguration}=await import('./configuration.js');
          return cases.map(d=>{try {writeConfiguration(d,schema);return false;}catch{return true;}});
        }''',dict(cases=[json.dumps(case) for case in [dangerous,bad_url,{**incoming,'events':[]},{**incoming,'__proto__':'unsupported'}]],schema=schema))
        assert all(rejected),rejected
        # Exercise actual HTTP, maintained graph, browser expiry and snapshot reset.
        spec=spec_for(feed_url)
        spec['history']=dict(server_events=8,browser_events=3)
        spec['steps'][0]['params']['threshold']=0.0
        spec['steps'][1]['params']['eligibility_threshold']=0.0
        await page.locator('[data-author="json"]').click()
        await page.locator('#spec').fill(json.dumps(spec))
        status,receipt=await validate(page)
        assert status==200,receipt
        await page.locator('#run').click()
        await completed(page)
        snapshot=manager.active.snapshot()
        assert len(snapshot['events'])==8 and snapshot['counts']['arrivals']==3
        source_stats=snapshot['sources']['news']['statistics']
        assert source_stats['poll_attempts']==3 and source_stats['poll_failures']==1
        assert source_stats['received_records']==5 and source_stats['dedup_suppressed']==2
        await expect(page.locator('#source-note')).to_contain_text('3 attempted, 2 succeeded, 1 failed')
        await expect(page.locator('#history-note')).to_contain_text('history truncated')
        await expect(page.locator('#run-totals')).to_contain_text('3')
        assert await page.locator('.studio-rank').count()==1
        await page.locator('#snapshot').click()
        await expect(page.locator('#notice')).to_contain_text('Snapshot consistent')
        await page.locator('[data-tab="report"]').click()
        async with page.expect_download() as dl:
            await page.locator('#export').click()
        history_path=OUTPUT/'retained.ndjson'
        await (await dl.value).save_as(str(history_path))
        lines=[json.loads(line) for line in history_path.read_text().splitlines()]
        assert lines[0]['schema_version']=='pipeline.history.v1' and lines[0]['history']['truncated']
        assert lines[0]['counts']==snapshot['counts']
        assert lines[0]['sources']['news']['statistics']==source_stats
        assert [e['seq'] for e in lines[1:]]==list(range(snapshot['seq']-2,snapshot['seq']+1))
        assert all(e['schema_version']=='pipeline.events.v1' for e in lines[1:])
        await expect(page.locator('#report-history-note')).to_contain_text('History truncated')
        # Force an expired cursor through the real SSE transport; snapshot frame
        # refresh must keep counters/rankings rather than replaying the tail twice.
        parity=await page.evaluate('''async snapshot=>{
          const {PipelineTransport}=await import('./transport.js');
          const {PipelineStore}=await import('./store.js');
          const updates=[];
          const empty={...snapshot,seq:0,events:[]};
          const transport=new PipelineTransport(empty,{update:s=>updates.push(structuredClone(s.project())),connection:()=>{},error:e=>{throw e;}});
          await transport.listen();
          const state=transport.store.project();
          transport.dispose();
          const replay=new PipelineStore(empty);
          for(const event of snapshot.events) {if(event.seq===1) replay.accept(event);}
          return {seq:state.seq,events:state.events.length,counts:state.counts,sources:state.sources,watchlists:state.watchlists,history:state.history,updates:updates.length};
        }''',snapshot)
        assert parity['seq']==snapshot['seq'] and parity['events']==3
        assert parity['counts']==snapshot['counts'] and parity['watchlists']==snapshot['watchlists']
        assert parity['sources']['news']['statistics']==source_stats
        assert parity['history']['truncated'] and parity['updates']>=1
        # Browser-only expiry while directly consuming a complete prefix: totals
        # continue after local eviction, including old ranked article text.
        browser_only=await page.evaluate('''async snapshot=>{
          const {PipelineStore}=await import('./store.js');
          const empty={...snapshot,seq:0,events:[]};
          const store=new PipelineStore(empty);
          let seq=0;
          const emit=(type,data,step_id='cuba_watch')=>store.accept({schema_version:'pipeline.events.v1',run_id:snapshot.run_id,seq:++seq,type,data,step_id,elapsed_s:seq,timing:{processing_s:.1},lineage:{input_ids:[]}});
          emit('article',{article:{id:'best',text:'Old winner'}},'news');
          emit('ranking_update',{query_id:'q',revision:1,items:[{article_id:'best',rank:1,score:.9}]});
          for(let i=0;i<50;i++) {emit('article',{article:{id:String(i),text:'New record'}},'news');emit('decision',{outcome:i===0?'error':'eligible'});}
          emit('ranking_update',{query_id:'late',revision:1,items:[{article_id:'late-best',rank:1,score:.95}],ranked_articles:[{id:'late-best',text:'Winner restored from actual heap',provenance:{feed_url:'https://rss.arxiv.org/rss/cs.AI'}}]});
          const s=store.project();return {late:s.articles['late-best'],counts:s.counts,seq:s.seq,events:s.events.length,articles:Object.keys(s.articles).length,best:s.articles.best.text,timing:s.steps.cuba_watch.timing.processing_s};
        }''',snapshot)
        assert browser_only['seq']==103 and browser_only['events']==3
        assert browser_only['counts']['arrivals']==51 and browser_only['counts']['inference_errors']==1
        assert browser_only['articles']<=5 and browser_only['best']=='Old winner'
        assert browser_only['timing']['samples']==52
        assert browser_only['late']['text']=='Winner restored from actual heap'
        assert not errors,errors
        await page.screenshot(path=str(OUTPUT/'history-report.png'),full_page=True)
        await browser.close()
        print(json.dumps(dict(status='passed',checks=['malformed/versioned file handling','unsaved overwrite decline/confirm','unvalidated draft export and normal validation','forms synchronized and receipt invalidated','all example fields round trip','credential/runtime export rejection','server and browser expiry','ranking and cumulative statistics survive','SSE expired cursor snapshot refresh','truncated NDJSON metadata','browser-only eviction without double counting'],page_errors=errors)))


if __name__=='__main__':
    asyncio.run(main())
