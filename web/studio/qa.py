"""Sequential real-browser Studio acceptance; actual graphs, explicitly fake HTTP."""

import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
from pathlib import Path
import socket
from urllib.parse import parse_qs, urlsplit

import httpx
from playwright.async_api import async_playwright, expect

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SHOTS = REPO / "docs/screenshots"


@asynccontextmanager
async def serve(settings=None):
    import uvicorn
    from vectraflow.pipeline.api import create_app
    from vectraflow.watchlist.engine import Settings
    from vectraflow.model.jev import create_jev_client

    fault = {"enabled": False}

    async def factory():
        client = create_jev_client("development-fake", "http://development.invalid")
        await client._http_client.aclose()

        def endpoint(request):
            if fault["enabled"]:
                return httpx.Response(503)
            payload = json.loads(request.content)
            token = payload["state"] + payload["questions"]["q"]["instructions"]
            score = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % 950 / 1000
            return httpx.Response(200, json={"model":"development-fake", "answers":{"q":{"noul":score}}})

        client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
        return client

    app = create_app(settings or Settings(client_factory=factory, max_run_s=30))
    ready = asyncio.Event()

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            ready.set()

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = Server(uvicorn.Config(app, log_level="error", access_log=False, ws="none"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        await asyncio.wait_for(ready.wait(), 120)
        yield f"http://127.0.0.1:{sock.getsockname()[1]}", app.state.manager, fault
    finally:
        await app.state.manager.close()
        server.should_exit = True
        await asyncio.wait_for(task, 15)
        sock.close()


async def click_tab(page, name):
    await page.locator(f'[data-tab="{name}"]').click()


async def validate(page):
    async with page.expect_response(lambda r: urlsplit(r.url).path == "/api/validate") as response:
        await page.locator("#validate").click()
    reply = await response.value
    body = await reply.json()
    if reply.ok:
        await page.wait_for_function("!document.querySelector('#validate').disabled")
    return reply.status, body


async def completed(page):
    await page.wait_for_function("document.querySelector('#run-status').textContent==='completed'", timeout=20000)
    await page.wait_for_function("!document.querySelector('#run').disabled")


async def snapshot(page):
    return await page.evaluate("""async () => {
      const label=document.querySelector('#execution-label').textContent;
      return label;
    }""")


async def run():
    SHOTS.mkdir(exist_ok=True)
    checks=[]
    async with serve() as (url, manager, fault), async_playwright() as pw:
        browser=await pw.chromium.launch(headless=True,args=["--disable-dev-shm-usage","--no-sandbox","--renderer-process-limit=1"])
        page=await browser.new_page(viewport={"width":1440,"height":1080},device_scale_factor=1)
        errors, requests=[],[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.on("request",lambda r:requests.append(r.url))
        page.set_default_timeout(10000)
        try:
            await page.goto(url)
            await page.wait_for_function("document.documentElement.dataset.ready==='true'")
            assert await page.locator("#author-form").is_visible()
            assert "share one draft" in await page.locator("#form-status").inner_text()
            assert await page.locator('[data-field="steps.0.params.k"]').get_attribute("max")=="10"
            await page.locator('[data-field="steps.0.params.k"]').fill("2")
            assert json.loads(await page.locator("#spec").input_value())["steps"][0]["params"]["k"]==2
            status, form_plan=await validate(page)
            assert status==200 and form_plan["plan"]["steps"][0]["params"]["k"]==2
            await page.locator('[data-field="steps.0.params.k"]').fill("3")
            assert await page.locator("#run").is_disabled()
            assert "DRAFT CHANGED" in await page.locator("#plan-status").inner_text()
            # Arrays use actual schema minItems/maxItems; new values need validation.
            await page.locator('[data-add="steps.0.params.questions"]').click()
            assert await page.locator('[data-add="steps.0.params.questions"]').is_disabled()
            for key, value in {"id":"travel", "name":"Travel", "question":"Does this article concern travel policy?"}.items():
                await page.locator(f'[data-field="steps.0.params.questions.1.{key}"]').fill(value)
            assert len(json.loads(await page.locator("#spec").input_value())["steps"][0]["params"]["questions"])==2
            status, two_questions=await validate(page)
            assert status==200 and len(two_questions["plan"]["steps"][0]["params"]["questions"])==2
            await page.locator('[data-path="steps.0.params.questions.1"]').get_by_role("button",name="Remove item",exact=True).click()
            assert await page.locator("#run").is_disabled()
            assert await page.locator('[data-path="steps.0.params.questions.0"]').get_by_role("button",name="Remove item",exact=True).is_disabled()
            await page.locator('[data-author="json"]').click()
            saved=json.loads(await page.locator("#spec").input_value())
            await page.locator("#spec").fill('{"broken":')
            assert await page.locator("#schema-form [data-field]").count()==0
            assert "malformed" in await page.locator("#form-status").inner_text()
            assert await page.locator("#run").is_disabled()
            saved["steps"][0]["params"]["k"]=4
            await page.locator("#spec").fill(json.dumps(saved))
            assert await page.locator('[data-field="steps.0.params.k"]').input_value()=="4"
            assert await page.locator("#run").is_disabled()
            await page.locator('[data-author="form"]').click()
            await page.screenshot(path=str(SHOTS/"studio-authoring-desktop.png"),full_page=True,animations="disabled")
            await page.set_viewport_size({"width":390,"height":844})
            assert await page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            await page.screenshot(path=str(SHOTS/"studio-authoring-mobile.png"),full_page=True,animations="disabled")
            await page.set_viewport_size({"width":1440,"height":1080})
            checks.append("Schema-driven watchlist fields and array constraints synchronize both editors; malformed JSON disables forms; every edit invalidates validation")

            # Model/source/output fields use the same schema renderer as params.
            await page.locator('#schema-form > details').filter(has=page.locator('[data-path="models"]')).locator('summary').click()
            await page.locator('[data-field="models.decision.backend"]').select_option("jev")
            await page.locator('[data-field="models.decision.model"]').fill("kev-latest")
            await page.locator('[data-optional="models.decision.checkpoint"]').check()
            # Structural edits preserve open sections.
            await page.locator('[data-field="models.decision.checkpoint"]').fill("pinned-test-checkpoint")
            status, no_live=await validate(page)
            assert status==200 and not no_live["can_run"] and await page.locator("#run").is_disabled()
            assert no_live["plan"]["spec"]["models"]["decision"]["checkpoint"]=="pinned-test-checkpoint"
            checks.append("Schema-driven model fields produce a pinned Jev draft; unconfigured live execution stays disabled without fallback")
            await page.locator("#example").select_option("w2e_watchlist")

            # A late validation response cannot authorize a newer form edit.
            intercepted, release = asyncio.Event(), asyncio.Event()
            async def delay_validation(route):
                response=await route.fetch()
                intercepted.set()
                await release.wait()
                await route.fulfill(response=response)
            await page.route('**/api/validate',delay_validation)
            pending=asyncio.create_task(validate(page))
            await asyncio.wait_for(intercepted.wait(),10)
            await page.locator('[data-field="steps.0.params.k"]').fill("2")
            release.set()
            assert (await pending)[0]==200
            assert await page.locator("#run").is_disabled()
            assert "VALIDATED" not in await page.locator("#plan-status").inner_text()
            await page.unroute('**/api/validate',delay_validation)
            await page.locator('[data-field="steps.0.params.k"]').fill("")
            assert json.loads(await page.locator("#spec").input_value())["steps"][0]["params"]["k"] is None
            status, _=await validate(page)
            assert status==422 and await page.locator("#run").is_disabled()
            await page.locator('[data-field="steps.0.params.k"]').fill("3")
            checks.append("Form edits invalidate in-flight validation; incomplete numeric fields remain explicit invalid drafts rather than coerced values")

            # Renderer capability check: a field added to the supplied schema has
            # no per-operator/browser implementation. This is not executable config.
            generated=await page.evaluate("""async () => {
              const {SchemaForm}=await import('./forms.js');
              const schema=await (await fetch('/api/schema')).json();
              const catalog=await (await fetch('/api/catalog')).json();
              const examples=await (await fetch('/api/examples')).json();
              const host=document.createElement('div'), status=document.createElement('p');let edited;
              schema.$defs.FilterParams.properties.future_option={type:'integer',minimum:2,maximum:7};
              schema.$defs.FilterParams.required.push('future_option');
              const spec=examples.find(e=>e.id==='w2e_filter').spec;spec.steps[0].params.future_option=3;
              const form=new SchemaForm(host,status,schema,catalog,text=>edited=JSON.parse(text));form.sync(JSON.stringify(spec));
              const input=host.querySelector('[data-field="steps.0.params.future_option"]');
              input.value='5';input.dispatchEvent(new Event('input'));
              return {min:input.min,max:input.max,value:edited.steps[0].params.future_option};
            }""")
            assert generated=={"min":"2","max":"7","value":5}
            checks.append("A supplied schema extension renders and edits automatically without a hardcoded operator form")
            await page.locator("#example").select_option("w2e_watchlist")
            await page.locator('[data-author="json"]').click()
            assert await page.locator("#run").is_disabled()
            assert set(await page.locator("#example option").evaluate_all("els=>els.map(e=>e.value)")) == {
                "w2e_watchlist", "mide_windows", "w2e_filter", "mide_aggregate", "w2e_map", "w2e_groups", "w2e_retrieval", "w2e_mide_join", "rss_news", "bluesky_posts", "__new__"}
            assert "Jev not configured" in await page.locator("#backend-status").inner_text()
            status, first=await validate(page)
            assert status==200
            assert await page.locator(".flow-node").evaluate_all("els=>els.map(e=>e.dataset.node)")==["news","cuba_watch","results"]
            await page.locator('[data-node="cuba_watch"]').click()
            assert "PublishTopK" in await page.locator("#node-details").inner_text()
            checks.append("Bundled JSON examples, schema, explicit model modes and server-authoritative flow load")

            edited=json.loads(await page.locator("#spec").input_value())
            edited["steps"][0]["params"]["k"]=2
            edited["source"]["count"]=16
            await page.locator("#spec").fill(json.dumps(edited,indent=2))
            assert await page.locator("#run").is_disabled()
            assert "DRAFT CHANGED" in await page.locator("#plan-status").inner_text()
            status, second=await validate(page)
            assert status==200 and second["plan"]["spec_sha256"]!=first["plan"]["spec_sha256"]
            assert second["plan"]["steps"][0]["params"]["k"]==2
            assert '"k": 2' in await page.locator("#node-details").inner_text()
            checks.append("Editing invalidates Run; revalidation changes the authoritative plan and inspected parameters")
            await page.screenshot(path=str(SHOTS/"studio-configure-desktop.png"),full_page=True,animations="disabled")

            await page.locator("#run").click()
            await page.wait_for_function("Number(document.querySelector('#run-totals strong')?.textContent)>0")
            assert await page.locator('[data-field="source.count"]').is_disabled()
            prefix=manager.active.snapshot()
            assert 0<prefix["counts"]["arrivals"]<16
            assert len(manager.active.materialized.graph.nodes)==3
            await completed(page)
            snap=manager.active.snapshot()
            assert snap["status"]=="completed" and snap["counts"]["arrivals"]==16
            assert snap["counts"]["ranking_updates"]>0
            assert all(len(r["items"])<=2 for queries in snap["watchlists"].values() for r in queries.values())
            assert "Fake inference · synthetic scores" in await page.locator("#execution-label").inner_text()
            assert await page.locator(".studio-rank").count()>0
            assert any(e["type"]=="ranking_update" and e["data"]["before_source_eof"] for e in snap["events"])
            checks.append("W2E browser Run executes a real graph, displays pre-EOF arrivals/decisions and incremental rankings")

            await page.locator('[data-node="cuba_watch"]').click()
            steps=await page.locator("#event-table [data-step]").evaluate_all("els=>els.map(e=>e.dataset.step)")
            assert steps and set(steps)=={"cuba_watch"}
            await page.locator("#event-table [data-event]").first.click()
            assert await page.locator("#detail").is_visible()
            assert "No generated explanation" in await page.locator("#detail-body").inner_text()
            await page.keyboard.press("Escape")
            await page.locator('[data-inspect="inputs"]').click()
            assert await page.locator(".input-item").count()==16
            await page.locator('[data-inspect="events"]').click()
            await page.screenshot(path=str(SHOTS/"studio-processing-desktop.png"),full_page=True,animations="disabled")
            checks.append("Step inspector filters exact logical identity, resolves input lineage and shows full actual event payloads")

            projected=await page.evaluate("""async snap=>{const {PipelineStore}=await import('./store.js');return new PipelineStore(snap).project();}""",snap)
            assert projected["counts"]==snap["counts"]
            assert projected["watchlists"]==snap["watchlists"] and projected["seq"]==snap["seq"]
            assert {k:v["event_types"] for k,v in projected["steps"].items()}=={k:v["event_types"] for k,v in snap["steps"].items()}
            for key, stats in snap["steps"].items():
                for metric, values in stats["timing"].items():
                    assert abs(projected["steps"][key]["timing"][metric]["mean"]-values["mean"])<1e-10
            await page.locator("#snapshot").click()
            await expect(page.locator("#notice")).to_contain_text("Snapshot consistent")
            await click_tab(page,"report")
            assert "cuba_watch" in await page.locator("#report-steps").inner_text()
            assert json.loads(await page.locator("#report-plan").text_content())==snap["plan"]
            async with page.expect_download() as download:
                await page.locator("#export").click()
            exported=[json.loads(line) for line in Path(await (await download.value).path()).read_text().splitlines()]
            assert exported==snap["events"]
            await page.screenshot(path=str(SHOTS/"studio-report-desktop.png"),full_page=True,animations="disabled")
            checks.append("Client projection matches consistent server snapshot, report uses emitted timing samples and trace export is exact")

            await click_tab(page,"configure")
            await page.locator("#example").select_option("mide_windows")
            spec=json.loads(await page.locator("#spec").input_value())
            spec["source"].update(count=9,arrival_rate=4.0)
            spec["steps"][0]["params"].update(threshold=0.0,max_window_size=3)
            spec["steps"][1]["params"]["k"]=1
            await page.locator("#spec").fill(json.dumps(spec,indent=2))
            await page.locator('[data-author="form"]').click()
            assert await page.locator('[data-field="steps.1.params.k"]').get_attribute("max")=="100"
            assert await page.locator('[data-field="steps.0.params.threshold"]').input_value()=="0"
            await page.locator('[data-field="steps.0.params.max_window_size"]').fill("4")
            assert json.loads(await page.locator("#spec").input_value())["steps"][0]["params"]["max_window_size"]==4
            await page.locator('[data-optional="steps.0.params.max_window_size"]').uncheck()
            assert "max_window_size" not in json.loads(await page.locator("#spec").input_value())["steps"][0]["params"]
            await page.locator('[data-optional="steps.0.params.max_window_size"]').check()
            await page.locator('[data-field="steps.0.params.max_window_size"]').fill("3")
            await page.locator('[data-field="steps.1.params.k"]').fill("1")
            await page.locator('[data-author="json"]').click()
            status, window_plan=await validate(page)
            assert status==200
            await page.locator('[data-node="important"]').click()
            assert "stories + important" in await page.locator("#node-details").inner_text()
            await page.locator("#run").click()
            await completed(page)
            windows=manager.active.snapshot()
            assert windows["counts"]["windows"]==3
            assert any(e["type"]=="window" and e["data"]["before_source_eof"] for e in windows["events"])
            await page.locator('[data-node="stories"]').click()
            rows=await page.locator("#event-table [data-step]").evaluate_all("els=>els.map(e=>e.dataset.step)")
            assert set(rows)=={"stories"}
            assert "window_closed" in await page.locator("#event-table").inner_text()
            await page.locator('[data-node="important"]').click()
            rows=await page.locator("#event-table [data-step]").evaluate_all("els=>els.map(e=>e.dataset.step)")
            assert set(rows)=={"important"}
            assert "window_closed" not in await page.locator("#event-table").inner_text()
            assert await page.locator(".window-result").count()==3
            await page.screenshot(path=str(SHOTS/"studio-windows-desktop.png"),full_page=True,animations="disabled")
            await page.set_viewport_size({"width":390,"height":844})
            assert await page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            await page.screenshot(path=str(SHOTS/"studio-mobile.png"),full_page=True,animations="disabled")
            await page.emulate_media(reduced_motion="reduce")
            assert await page.locator(".studio-progress span").evaluate("el=>getComputedStyle(el).transitionDuration")=="0s"
            await page.emulate_media(reduced_motion="no-preference")
            await page.set_viewport_size({"width":1440,"height":1080})
            checks.append("MiDe runs real WindowedOp; shared-node sem_window and sem_topk retain separate inspection; mobile has no overflow")

            await click_tab(page,"configure")
            await page.locator("#example").select_option("w2e_filter")
            spec=json.loads(await page.locator("#spec").input_value())
            spec["source"].update(count=8,arrival_rate=4.0)
            # All fixture scores are < .95; zero exercises inclusive admission.
            spec["steps"][0]["params"]["threshold"]=0.0
            await page.locator("#spec").fill(json.dumps(spec,indent=2))
            await page.locator('[data-author="form"]').click()
            assert await page.locator('[data-field="steps.0.params.threshold"]').get_attribute("min")=="0"
            await page.locator('[data-field="steps.0.params.threshold"]').fill("0.5")
            status, _=await validate(page)
            assert status==200
            await page.locator('[data-field="steps.0.params.threshold"]').fill("0")
            assert await page.locator("#run").is_disabled()
            await page.locator('[data-author="json"]').click()
            status, filter_plan=await validate(page)
            assert status==200 and filter_plan["plan"]["steps"][0]["input_type"]=="article.v1"
            assert await page.locator(".flow-node").evaluate_all("els=>els.map(e=>e.dataset.node)")==["news","cuba_filter","results"]
            await page.locator("#run").click()
            await completed(page)
            filtered=manager.active.snapshot()
            assert filtered["status"]=="completed" and len(manager.active.materialized.graph.nodes)==3
            membership=[e for e in filtered["events"] if e["type"]=="filter_result"]
            assert len(membership)==8 and all(e["data"]["emitted"] for e in membership)
            assert any(e["data"]["before_source_eof"] for e in membership)
            await page.locator('[data-node="cuba_filter"]').click()
            assert set(await page.locator("#event-table [data-step]").evaluate_all("els=>els.map(e=>e.dataset.step)"))=={"cuba_filter"}
            assert "filter_result" in await page.locator("#event-table").inner_text()
            await page.locator('[data-inspect="inputs"]').click()
            assert await page.locator(".input-item").count()==8
            await page.locator('[data-inspect="events"]').click()
            assert await page.locator(".generic-output").count()==8
            await page.locator(".generic-output summary").first.click()
            assert filtered["articles"][membership[0]["lineage"]["input_ids"][0]]["text"] in await page.locator(".generic-output pre").first.inner_text()
            await page.screenshot(path=str(SHOTS/"studio-filter-desktop.png"),full_page=True,animations="disabled")
            await click_tab(page,"report")
            assert "filter_result · 8" in await page.locator("#report-steps").inner_text()
            assert json.loads(await page.locator("#report-plan").text_content())==filter_plan["plan"]
            checks.append("Third operator executes maintained CTS filter; generic inspector, output viewer and report require no filter-specific rendering")

            # Interrupt a connection after four genuine frames, then reconnect to
            # the actual retained run endpoint. No synthetic browser decisions.
            cursors=[]
            async def interrupted(route):
                cursor=int(parse_qs(urlsplit(route.request.url).query)["after"][0]);cursors.append(cursor)
                if len(cursors)==1:
                    body="".join(f"id: {e['run_id']}:{e['seq']}\nevent: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in windows["events"][:4])
                    await route.fulfill(status=200,content_type="text/event-stream",body=body)
                else:
                    await route.continue_()
            await page.route(f"**/api/runs/{windows['run_id']}/events?*",interrupted)
            empty={**windows,"events":[],"seq":0}
            reconnected=await page.evaluate("""async snapshot=>{
              const {PipelineTransport}=await import('./transport.js');
              const statuses=[];const transport=new PipelineTransport(snapshot,{update:()=>{},connection:s=>statuses.push(s),error:e=>{throw e;}});
              await transport.listen();return {events:transport.store.events,statuses};
            }""",empty)
            assert reconnected["events"]==windows["events"] and cursors==[0,4]
            assert any("Reconnecting" in x for x in reconnected["statuses"])
            await page.unroute(f"**/api/runs/{windows['run_id']}/events?*",interrupted)
            checks.append("SSE adapter reconnects from the last actual sequence and recovers every retained frame")

            # Unfamiliar typed payload: generic inspector/store contract, not a new operator.
            unknown=await page.evaluate("""async snapshot=>{
              const {PipelineStore}=await import('./store.js');const store=new PipelineStore({...snapshot,events:[],seq:0});
              store.accept({schema_version:'pipeline.events.v1',run_id:snapshot.run_id,seq:1,type:'group_updated',step_id:'important',elapsed_s:.2,
                lineage:{input_ids:['input-1']},timing:{processing_s:.2},data:{group_id:'story-7',members:['input-1'],label:'Diplomatic visit'}});
              return {events:store.forStep('important'),stats:store.project().steps.important};
            }""",windows)
            assert unknown["events"][0]["data"]["group_id"]=="story-7"
            assert unknown["stats"]["event_types"]=={"group_updated":1}
            checks.append("Generic store accepts unknown typed payloads with lineage/timing, without score or ranking assumptions")

            await click_tab(page,"configure")
            await page.locator("#example").select_option("mide_windows")
            invalid=json.loads(await page.locator("#spec").input_value());invalid["steps"][0]["op"]="not_supported"
            await page.locator("#spec").fill(json.dumps(invalid))
            status, _=await validate(page)
            assert status==422 and await page.locator("#run").is_disabled()
            assert await page.locator("#errors").is_visible()
            live=json.loads(await page.locator("#spec").input_value());live["steps"][0]["op"]="sem_window"
            live["models"]["decision"]={"backend":"jev","model":"kev-latest","checkpoint":"test-checkpoint"}
            await page.locator("#spec").fill(json.dumps(live))
            status, receipt=await validate(page)
            assert status==200 and not receipt["can_run"] and await page.locator("#run").is_disabled()
            assert "server-side Jev configuration" in await page.locator("#notice").inner_text()
            checks.append("Unsupported drafts cannot run; live mode requires explicit server-side configuration with no paid fallback")

            await page.locator("#example").select_option("w2e_watchlist")
            slow=json.loads(await page.locator("#spec").input_value());slow["source"].update(count=50,arrival_rate=1.0)
            await page.locator("#spec").fill(json.dumps(slow));await validate(page)
            await page.locator("#run").click()
            await page.wait_for_function("Number(document.querySelectorAll('#run-totals strong')[1]?.textContent)>0")
            await page.locator("#cancel").click()
            await page.wait_for_function("document.querySelector('#run-status').textContent==='cancelled'")
            assert manager.active.task.done()
            cancelled=manager.active.snapshot()
            assert cancelled["cleanup_complete"] and cancelled["counts"]["decisions"]>0 and cancelled["counts"]["arrivals"]<50
            assert all(op._task is None or op._task.done() for op in manager.active.materialized.nodes.values())
            checks.append("Browser cancellation cleans graph tasks and clients, retains emitted decisions and releases the single run slot")

            fault["enabled"]=True
            await click_tab(page,"configure")
            failing=json.loads(await page.locator("#spec").input_value());failing["source"].update(count=6,arrival_rate=10.0)
            await page.locator("#spec").fill(json.dumps(failing));await validate(page)
            await page.locator("#run").click()
            await page.wait_for_function("document.querySelector('#run-status').textContent==='failed'")
            assert await page.locator("#errors").is_visible()
            failed=manager.active.snapshot()
            assert failed["counts"]["inference_errors"]>0 and failed["cleanup_complete"]
            assert not failed["watchlists"]
            await page.locator('[data-node="cuba_watch"]').click()
            assert "inference_failed" in await page.locator("#event-table").inner_text()
            await page.locator("#snapshot").click()
            assert await page.locator("#errors").is_visible()
            checks.append("Actual injected HTTP inference failures stay visible in inspector, snapshot and report; no zero-score result is fabricated")

            assert not errors,errors
            assert all(urlsplit(request).hostname=="127.0.0.1" for request in requests)
            assert "http://development.invalid" not in json.dumps(failed)
            result={"status":"passed","checks":checks,"browser":"Chromium headless","viewports":[[1440,1080],[390,844]],
                    "screenshots":[str(p.relative_to(REPO)) for p in sorted(SHOTS.glob('studio-*.png')) if p.name != "studio-failure.png"],"console_errors":errors,
                    "inference":"fake HTTP only; actual maintained operators and ExecutionGraph"}
            (ROOT/"qa-results.json").write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps(result,indent=2),flush=True)
        except Exception:
            await page.screenshot(path=str(SHOTS/"studio-failure.png"),full_page=True)
            raise
        finally:
            await browser.close()


if __name__=="__main__":
    asyncio.run(run())
