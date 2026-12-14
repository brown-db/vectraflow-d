"""Focused form/API parity checks; no model requests or model services."""

import asyncio
import json

from playwright.async_api import async_playwright

from qa import serve


async def run():
    async with serve() as (url, _, _), async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=[
            "--disable-dev-shm-usage", "--no-sandbox", "--renderer-process-limit=1"])
        page = await browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            await page.goto(url)
            await page.wait_for_function("document.documentElement.dataset.ready==='true'")
            result = await page.evaluate("""async () => {
              const {SchemaForm}=await import('./forms.js');
              const schema=await (await fetch('/api/schema')).json();
              const catalog=await (await fetch('/api/catalog')).json();
              const examples=await (await fetch('/api/examples')).json();
              const host=document.createElement('div'), status=document.createElement('p');let edited;
              const form=new SchemaForm(host,status,schema,catalog,text=>edited=JSON.parse(text));
              const map=examples.find(e=>e.id==='w2e_map').spec;
              form.sync(JSON.stringify(map));
              const mapInput=host.querySelector('[data-field="steps.1.params.instruction"]');
              if (!mapInput) throw new Error(status.textContent);
              mapInput.value='Use the extracted fields.';mapInput.dispatchEvent(new Event('input'));
              const validate=async spec => (await fetch('/api/validate',{
                method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({spec})})).status;
              const chainStatus=await validate(edited);
              const retrieval=examples.find(e=>e.id==='w2e_retrieval').spec;
              retrieval.references.fields={country:'str',population:'int',weight:'float',active:'bool'};
              retrieval.references.rows=[{id:'cuba',value:{country:'Cuba',population:10,weight:0.5,active:true}}];
              retrieval.references.changes=[];
              form.sync(JSON.stringify(retrieval));
              const fields={};
              for (const name of ['country','population','weight','active']) {
                const input=host.querySelector(`[data-field="references.rows.0.value.${name}"]`);
                if (!input) throw new Error(status.textContent);
                fields[name]={type:input.type,step:input.step};
                if (name==='population') input.value='12';
                if (name==='weight') input.value='0.75';
                if (name==='active') input.checked=false;
                input.dispatchEvent(new Event('input'));
              }
              const typed=structuredClone(edited.references.rows[0].value);
              const referenceStatus=await validate(edited);
              // Schema-renderable unsupported orders still fail on the authoritative API.
              const invalid=examples.find(e=>e.id==='w2e_watchlist').spec;
              const filter=examples.find(e=>e.id==='w2e_filter').spec.steps[0];
              invalid.steps.push(filter);
              form.sync(JSON.stringify(invalid));
              return {chainStatus,referenceStatus,fields,typed,
                unsupportedStatus:await validate(invalid),unsupportedEditable:form.draft!==null};
            }""")
            assert result["chainStatus"] == result["referenceStatus"] == 200
            assert result["typed"] == {"country": "Cuba", "population": 12, "weight": .75, "active": False}
            assert result["fields"]["population"] == {"type": "number", "step": "1"}
            assert result["fields"]["weight"] == {"type": "number", "step": "any"}
            assert result["fields"]["active"]["type"] == "checkbox"
            assert result["unsupportedStatus"] == 422 and result["unsupportedEditable"]
            assert not errors, errors
            print(json.dumps({"status": "passed", "checks": [
                "Composed map forms edit a draft accepted by the API",
                "Typed reference scalars retain types through form edits and API validation",
                "Unsupported compositions remain editable and fail API validation"], "page_errors": errors}))
        finally:
            await browser.close()


if __name__ == "__main__":
    asyncio.run(run())
