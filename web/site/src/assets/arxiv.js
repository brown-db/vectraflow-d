// Captured observations only. No scoring, ranking or pipeline execution.
const $=id=>document.getElementById(id);
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let data, position=0, observations=[];
const title=id=>data.articles[id].text.split('\n')[0];
const utc=stamp=>new Date(stamp).toISOString().replace('T',' ').replace(/\.\d+Z$/,' UTC');
function paper(id) {
  const article=data.articles[id];
  $('arxiv-detail-title').textContent=title(id);
  const url=article.provenance?.url;
  const link=url&&/^https:\/\/arxiv\.org\/abs\//.test(url)?`<p><a href="${esc(url)}" target="_blank" rel="noopener">Open source paper on arXiv</a></p>`:'';
  $('arxiv-detail-body').innerHTML=`<p class="small-copy">Captured RSS title and abstract · published ${esc(article.published_at)}</p><pre>${esc(article.text)}</pre>${link}<details><summary>Captured source provenance</summary><pre>${esc(JSON.stringify(article.provenance,null,2))}</pre></details>`;
  $('arxiv-detail').showModal();
}
function render() {
  const event=observations[position], previous=observations[position-1];
  const items=event.data.items, old=previous?.data.items;
  const oldIDs=new Set(old?.map(item=>item.article_id));
  const nowIDs=new Set(items.map(item=>item.article_id));
  $('arxiv-revision').value=String(position);
  $('arxiv-question').textContent=data.plan.spec.steps.find(s=>s.id==='research_watch').params.questions.find(q=>q.id===$('arxiv-query').value).question;
  $('arxiv-state').textContent=`Revision ${event.data.revision} · ${utc(event.emitted_at)} · ${position+1} of ${observations.length} saved states${position===0?' · earlier membership unavailable':''}`;
  $('arxiv-ranking').innerHTML=items.map(item=>`<li><span class="rank">${String(item.rank).padStart(2,'0')}</span><button type="button" data-paper="${esc(item.article_id)}">${esc(title(item.article_id))}${old&&!oldIDs.has(item.article_id)?'<span class="entered">Entered</span>':''}</button><span class="score">${item.score.toFixed(4)}</span></li>`).join('');
  if (!old) {
    $('arxiv-change').innerHTML='<p>First saved state. Earlier membership is unavailable.</p>';
  } else {
    const entered=items.filter(item=>!oldIDs.has(item.article_id));
    const departed=old.filter(item=>!nowIDs.has(item.article_id));
    const moved=items.filter(item=>oldIDs.has(item.article_id)&&old.find(o=>o.article_id===item.article_id).rank!==item.rank);
    const list=(label,values)=>`<p><strong>${label}</strong></p><ul>${values.map(item=>`<li>${esc(title(item.article_id))}</li>`).join('')||'<li>None</li>'}</ul>`;
    $('arxiv-change').innerHTML=`<p>Since revision ${previous.data.revision}.</p>${list('Entered',entered)}${list('Departed',departed)}<p>${moved.length} retained ${moved.length===1?'item changed':'items changed'} rank.</p>`;
  }
  $('arxiv-event').textContent=JSON.stringify(event,null,2);
  $('arxiv-prev').disabled=position===0;
  $('arxiv-next').disabled=position===observations.length-1;
  $('arxiv-latest').disabled=position===observations.length-1;
}
function query() {
  observations=data.rankings.filter(e=>e.data.query_id===$('arxiv-query').value);
  $('arxiv-revision').innerHTML=observations.map((e,i)=>`<option value="${i}">Revision ${e.data.revision} · ${utc(e.emitted_at)}</option>`).join('');
  position=observations.length-1;render();
}
const assessments=[
  ['Global Importance Estimation','Direct inference match: the captured abstract describes a training-free KV-cache eviction method.'],
  ['FastRoverVLA','A questionable match for repeated text decisions: it studies reuse of vehicle plans and refresh cadence. It nevertheless finished fifth in the inference shortlist.'],
  ['CompAct-Bench','A borderline omission: evaluating context compaction can inform repeated-context decisions, but this paper was rejected.'],
  ['When Does Depth Matter','A reasonable rejection for this systems question: the captured abstract concerns internal layer depth and in-context learning.'],
  ['ReflectScene','A reasonable rejection: the closed loop refines 3D scene generation, outside the standing systems questions.'],
  ['Context as a Resource','An adjacent match: separating concurrent agent contexts offers scheduling ideas, while the workload differs from continuous text-query operators.'],
];
function samples() {
  $('arxiv-samples').innerHTML=data.decision_samples.map(sample=>{
    const label=title(sample.article_id);
    const decision=sample.events.find(e=>e.type==='decision');
    const outcome=sample.events.find(e=>e.type==='filter_result');
    const assessment=assessments.find(([prefix])=>label.startsWith(prefix))?.[1]??'';
    return `<details><summary>${esc(label)}</summary><p class="sample-score">${decision&&outcome?`Filter ${esc(outcome.data.outcome)} · score ${decision.data.score.toFixed(4)} · events ${decision.seq}, ${outcome.seq}`:'Individual filter events are unavailable in the retained suffix.'}</p><p>Reviewer assessment: ${esc(assessment)}</p><p><button class="button button-quiet" data-paper="${esc(sample.article_id)}">Inspect captured abstract</button></p><details><summary>Original retained filter events</summary><pre>${esc(JSON.stringify(sample.events,null,2))}</pre></details></details>`;
  }).join('');
}
$('arxiv-close').addEventListener('click',()=>$('arxiv-detail').close());
const dialog=$('arxiv-detail');
let startedOutside=false;
function outsideDialog(event) {
  if(event.target!==dialog) return false;
  const bounds=dialog.getBoundingClientRect();
  return event.clientX<bounds.left||event.clientX>bounds.right||event.clientY<bounds.top||event.clientY>bounds.bottom;
}
dialog.addEventListener('pointerdown',event=>{startedOutside=outsideDialog(event);});
dialog.addEventListener('click',event=>{
  if(startedOutside&&outsideDialog(event)) dialog.close();
  startedOutside=false;
});
document.addEventListener('click',event=>{const target=event.target.closest('[data-paper]');if(target) paper(target.dataset.paper);});
$('arxiv-query').addEventListener('change',query);
$('arxiv-revision').addEventListener('change',()=>{position=Number($('arxiv-revision').value);render();});
$('arxiv-prev').addEventListener('click',()=>{position--;render();});
$('arxiv-next').addEventListener('click',()=>{position++;render();});
$('arxiv-latest').addEventListener('click',()=>{position=observations.length-1;render();});
try {
  const response=await fetch(new URL('../arxiv/observations.json',import.meta.url));
  if(!response.ok) throw new Error('The captured observation asset is unavailable.');
  data=await response.json();
  if(data.schema_version!=='site.arxiv_observations.v1'||data.complete_recording!==false||!data.rankings.length) throw new Error('Unsupported captured observations.');
  query();samples();
  $('arxiv-loading').hidden=true;$('arxiv-explorer').hidden=false;
  document.documentElement.dataset.arxivReady='true';
} catch(error) {
  $('arxiv-loading').hidden=true;$('arxiv-error').textContent=`Could not open captured observations: ${error.message}`;$('arxiv-error').hidden=false;
}
