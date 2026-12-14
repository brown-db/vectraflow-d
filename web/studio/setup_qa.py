"""Configure native llama.cpp decisions using the shared model forms and real graph."""
import asyncio
import json
from pathlib import Path

from playwright.async_api import async_playwright,expect
from qa import serve,validate,completed
from tests.test_studio_setup import configuration,llama_settings,MODEL,SECRET


async def main():
    cfg,calls,_=llama_settings()
    async with serve(cfg) as (base,manager,_),async_playwright() as pw:
        browser=await pw.chromium.launch(headless=True,args=['--disable-dev-shm-usage','--no-sandbox','--renderer-process-limit=1'])
        page=await browser.new_page(viewport={'width':1440,'height':1080})
        errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
        try:
            await page.goto(base)
            await page.wait_for_function("document.documentElement.dataset.ready==='true'")
            spec=configuration();spec['models']['decision'].pop('verification')
            await page.locator('[data-author="json"]').click()
            await page.locator('#spec').fill(json.dumps(spec))
            status,_=await validate(page)
            assert status==422 and await page.locator('#run').is_disabled()
            await page.locator('[data-author="form"]').click()
            await page.locator('[data-section="models"]').evaluate('node=>node.open=true')
            await page.locator('[data-optional="models.decision.verification"]').check()
            await page.locator('[data-field="models.decision.verification"]').select_option('model_identity')
            assert json.loads(await page.locator('#spec').input_value())['models']['decision']['model']==MODEL
            status,receipt=await validate(page)
            assert status==200 and receipt['can_run']
            assert receipt['plan']['spec']['models']['decision']['verification']=='model_identity'
            await page.locator('#run').click()
            await completed(page)
            await expect(page.locator('#execution-label')).to_contain_text('model identity checked; weights not verified')
            snapshot=manager.active.snapshot()
            assert snapshot['counts']['arrivals']==3 and snapshot['counts']['decisions']==3
            assert snapshot['provenance']['models']['decision']['checkpoint_verified'] is False
            assert snapshot['provenance']['models']['decision']['model_identity_verified'] is True
            assert calls.count(('POST','/v1/systemone'))==3
            assert await page.locator('.studio-rank').count()>0
            await page.locator('[data-tab="configure"]').click()
            async with page.expect_download() as download:
                await page.locator('#export-config').click()
            output=Path('.verification/studio-setup-qa')
            output.mkdir(parents=True,exist_ok=True)
            path=output/'llamacpp-config.json'
            await (await download.value).save_as(str(path))
            exported=json.loads(path.read_text())
            assert exported['models']['decision']['verification']=='model_identity'
            assert SECRET not in path.read_text() and cfg.jev_url not in path.read_text()
            await page.locator('[data-optional="models.decision.checkpoint"]').check()
            await page.locator('[data-field="models.decision.checkpoint"]').fill('wrong-pin')
            status,_=await validate(page)
            assert status==422 and await page.locator('#run').is_disabled()
            await expect(page.locator('#errors')).to_contain_text('model_identity does not verify a checkpoint')
            await page.screenshot(path=str(output/'model-configuration.png'),full_page=True)
            assert not errors,errors
            print(json.dumps({'status':'passed','checks':['strict checkpoint default','explicit identity-only selection in shared forms','native SystemOne decisions through real graph','honest checkpoint provenance and execution label','configuration round trip without endpoints or credentials','contradictory pin fails validation'],'page_errors':errors}))
        finally:
            await browser.close()


if __name__=='__main__':
    asyncio.run(main())
