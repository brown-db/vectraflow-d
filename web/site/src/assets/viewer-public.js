// Public presentation adapter. The shared Studio store and validator are unchanged.
const select=document.getElementById('recording');
const wanted=new URL(location.href).searchParams.get('capture');
const resultsButton=document.getElementById('show-results');
resultsButton.disabled=true;
const response=await fetch(new URL('./examples.json',import.meta.url));
const examples=response.ok?await response.json():[];
function presentation() {
  for(const option of select.options) {
    const example=examples.find(item=>item.id===option.value);
    if(example) option.textContent=example.title;
  }
  resultsButton.disabled=select.getAttribute('aria-busy')!=='false';
}
function ready() {
  if (document.documentElement.dataset.ready!=='true') return false;
  document.title='VectraFlow-D · recorded pipelines';
  document.querySelector('.studio-intro').textContent='Inspect a fixed pipeline and its original model outputs. Playback requires no backend or credentials.';
  if (wanted) {
    if ([...select.options].some(o=>o.value===wanted)) {
      select.value=wanted;select.dispatchEvent(new Event('change'));
    } else {
      document.getElementById('notice').textContent='That recording is unavailable. Choose one of the eight captured examples below.';
    }
  }
  presentation();return true;
}
if (!ready()) {
  const observer=new MutationObserver(()=>{if(ready()) observer.disconnect();});
  observer.observe(document.documentElement,{attributes:true,attributeFilter:['data-ready']});
}
new MutationObserver(presentation).observe(select,{attributes:true,attributeFilter:['aria-busy']});
select.addEventListener('change',presentation);
resultsButton.addEventListener('click',()=>{
  const seek=document.getElementById('recording-seek');
  seek.value='1000';seek.dispatchEvent(new Event('input'));
  document.querySelector('[data-tab="processing"]').click();
  document.getElementById('notice').textContent='Showing the complete captured results. Restart or seek to explore the original event sequence.';
  document.getElementById('results').scrollIntoView({block:'nearest'});
});

// Present recorded fields without changing captured events or the replay store.
function outputPreview(value) {
  if (!value || typeof value!=='object') return null;
  const preview=document.createElement('span');
  preview.className='output-preview';
  function line(text,label='',primary=false) {
    if (text===null || text===undefined || text==='') return;
    const item=document.createElement('span');
    item.className=label&&!primary?'output-field':'output-excerpt';
    item.textContent=label?`${label}: ${text}`:String(text);
    preview.append(item);
  }
  if (value.left && value.right) {
    line(value.left.text,'Left',true);
    line(value.right.text,'Right',true);
    line(value.similarity,'Similarity');
  } else if (Array.isArray(value.rankings)) {
    for (const ranking of value.rankings) {
      const reference=Object.values(ranking.reference??{}).join(' · ');
      line(ranking.prompt,reference||ranking.entity_id||'Question');
      for (const selected of ranking.selected??[]) line(selected.text??selected.input_id);
    }
  } else {
    line(value.text??value.summary??value.value?.summary);
    for (const [field,label] of Object.entries({country:'Country',development:'Development',
      category:'Category',is_diplomatic:'Diplomatic',group_name:'Group',group_description:'Group description'})) {
      line(value[field],label);
    }
  }
  return preview.childElementCount?preview:null;
}
function previewOutputs() {
  for (const output of document.querySelectorAll('#results .generic-output')) {
    const summary=output.querySelector('summary');
    if (summary.dataset.preview) continue;
    const raw=output.querySelector('pre');
    if (!raw) continue;
    const preview=outputPreview(JSON.parse(raw.textContent));
    summary.dataset.preview='true';
    if (preview) summary.append(preview);
  }
}
new MutationObserver(previewOutputs).observe(document.getElementById('results'),{childList:true,subtree:true});
previewOutputs();
const detailClose=document.getElementById('detail-close');
detailClose.textContent='×';
detailClose.classList.add('dialog-close');
const detailBody=document.getElementById('detail-body');
new MutationObserver(()=>{
  if (detailBody.querySelector('.output-preview,.full-text')) return;
  const raw=detailBody.querySelector('pre');
  if (!raw) return;
  const event=JSON.parse(raw.textContent);
  const preview=outputPreview(event.data?.value??event.data?.article);
  if (preview) raw.before(preview);
}).observe(detailBody,{childList:true});
