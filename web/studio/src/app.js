import {operatorDisplay,configurationV2,historicalNote} from './display.js';
import {exportHistory} from './store.js';
import {readConfiguration,writeConfiguration} from './configuration.js';
import {request, PipelineTransport} from './transport.js';
import {SchemaForm} from './forms.js';
import {RecordedPipelineTransport, fetchRecording, readRecording} from './recorded.js?v=studio-import-2';

const $ = id=>document.getElementById(id);
const esc = value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const json = value=>esc(JSON.stringify(value,null,2));
const duration = value=>typeof value === 'number' ? `${value.toFixed(3)} s` : 'Not emitted';
const modelScore = value=>typeof value === 'number' ? value.toFixed(3) : '—';
let examples=[], catalog, validation=null, lastPlan=null, validatedText='', draftRevision=0;
let tab='configure', inspector='events', selected=null, transport=null, store=null, state=null, starting=false, validating=false;
let resultKey='', currentRunPlan=null;
let form, configurationSchema, cleanDraft="";
const replayOnly=document.documentElement.dataset.replayOnly==='true';
let recorded=false, savedDraft=null, recordingEntries=[], recordingBase, recordingLoad=0, loadingRecording=false;

function active() {return !recorded && (starting || (state && !state.cleanup_complete));}
function displayPlan() {return tab === 'configure' ? validation?.plan ?? lastPlan : currentRunPlan ?? validation?.plan ?? lastPlan;}
function error(error) {
  const details = error.details?.length ? error.details.map(e=>`${e.path}: ${e.message}`) : [error.message ?? String(error)];
  $('errors').innerHTML = `<ul>${details.map(x=>`<li>${esc(x)}</li>`).join('')}</ul>`;
  $('errors').hidden=false;
}
function clearError() {$('errors').hidden=true;}
function notice(text) {$('notice').textContent=text;}
function recordingFeedback(text,status) {
  $('recording-feedback').textContent=text;
  $('recording-feedback').dataset.state=status;
}

function controls() {
  const busy = active();
  $('download-v2-config').hidden=!recorded;
  $('spec-version').textContent=`${recorded ? state?.plan.spec.schema_version ?? lastPlan?.spec.schema_version : 'pipeline.v2'} · JSON`;
  $("config-file").disabled=Boolean(busy||recorded||validating||loadingRecording);
  $("import-config").disabled=Boolean(busy||recorded||validating||loadingRecording||!configurationSchema);
  $("export-config").disabled=Boolean(recorded||replayOnly||!configurationSchema);
  $('spec').disabled=Boolean(busy||recorded); $('example').disabled=Boolean(busy||recorded);
  form?.setBusy(Boolean(busy||recorded));
  $('validate').disabled=Boolean(busy||recorded||loadingRecording||validating||!examples.length);
  $('run').disabled=Boolean(busy||recorded||loadingRecording||!validation?.can_run||validatedText!==$('spec').value);
  $('cancel').disabled=Boolean(recorded||!state||state.cleanup_complete||starting);
  $('snapshot').disabled=recorded||!transport; $('reconnect').disabled=recorded||!transport || Boolean(state?.cleanup_complete);
  $('export').disabled=!store?.events.length;
  $('run-status').textContent=recorded ? `${transport?.playing?'Playing':transport?.position>=transport?.duration?'Replay complete':'Paused'} · captured ${state?.status??'created'}` : starting ? 'Starting…' : state ? `${state.status}${state.cleanup_complete ? '' : ' · active'}` : 'No run';
  $('recording').disabled=Boolean(busy||validating);
  $('recording').setAttribute('aria-busy',String(loadingRecording));
  $('recording-file').disabled=Boolean(busy||validating);
  $('return-editor').hidden=!recorded||replayOnly;
  $('playback-controls').hidden=!recorded;
  $('play-recording').textContent=transport?.playing?'Pause':recorded&&transport.position>=transport.duration?'Replay':'Play';
}

function switchTab(value) {
  tab=value;
  document.querySelectorAll('[data-tab]').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.tab===tab)));
  for (const name of ['configure','processing','report']) $(`pane-${name}`).hidden=name!==tab;
  renderFlow(); renderNode(); renderRun();
}

function nodes(plan) {
  if (!plan) return [];
  if (plan.logical_nodes) return plan.logical_nodes.map(node=>operatorDisplay(plan.spec,node));
  const source={id:plan.spec.source.id,label:({rss:'RSS / Atom source',jetstream:'Bluesky Jetstream source',replay:'Replay source'})[plan.spec.source.type],op:plan.spec.source.type,params:plan.spec.source,
    binding:plan.runtime_nodes.find(n=>n.id===plan.spec.source.id)};
  const output={id:plan.spec.output.id,label:'Event output',op:plan.spec.output.type,params:plan.spec.output,
    binding:plan.runtime_nodes.find(n=>n.id===plan.spec.output.id)};
  const byId=new Map([source,...plan.steps,output].map(n=>[n.id,n]));
  // Follow the server's actual logical edges; never build a graph from the draft.
  return [plan.spec.source.id,...plan.logical_edges.map(edge=>edge[1])].map(id=>operatorDisplay(plan.spec,byId.get(id)));
}

function renderFlow() {
  const plan=displayPlan();
  const list=nodes(plan);
  if (!list.length) {$('flow').innerHTML='<p class="muted">Validate the specification to see the flow that will actually execute.</p>'; $('plan-status').textContent='Awaiting validation'; return;}
  if (!list.some(n=>n.id===selected)) selected=list[0].id;
  $('plan-status').textContent=recorded ? `RECORDED PLAN · ${plan.spec_sha256.slice(0,12)}` : tab==='configure'&&!validation ? 'DRAFT CHANGED · revalidate before running' : `${tab!=='configure'&&currentRunPlan?'RUN PLAN':'VALIDATED'} · ${plan.spec_sha256.slice(0,12)}`;
  $('flow').innerHTML=list.map((node,i)=>`${i?(plan.spec.right_source&&i===1?'<span class="flow-combine" aria-label="two inputs">+</span>':'<span class="flow-edge" aria-hidden="true"></span>'):''}<button class="flow-node" data-node="${esc(node.id)}" aria-pressed="${node.id===selected}"><strong>${esc(node.label??node.op)}</strong><small>${esc(node.id)} · ${esc(node.op)}</small></button>`).join('');
}

function renderNode() {
  const plan=displayPlan(), node=nodes(plan).find(n=>n.id===selected);
  $('node-tag').textContent=node?.id??'—';
  if (!node) {$('node-details').innerHTML='<p class="muted">Select a node in the validated flow to inspect its configuration.</p>';return;}
  const profile=node.model ? plan.spec.models[node.model] : null;
  const shared=plan.steps.filter(s=>s.binding.node_id===(node.binding?.node_id??node.id)).map(s=>s.id);
  $('node-details').innerHTML=`<div class="node-title"><strong>${esc(node.label??node.op)}</strong><span class="mono subtle">${esc(node.op)}</span></div><dl><dt>Stable ID</dt><dd class="mono">${esc(node.id)}</dd><dt>Implementation</dt><dd>${esc(node.binding?.implementation)}</dd>${node.binding?.adapter?`<dt>Publication adapter</dt><dd>${esc(node.binding.adapter)}</dd>`:''}${node.binding?.node_id?`<dt>Runtime node</dt><dd class="mono">${esc(node.binding.node_id)}</dd>`:''}${shared.length>1?`<dt>Shares runtime</dt><dd>${esc(shared.join(' + '))}</dd>`:''}${node.window_scope?`<dt>Window scope</dt><dd>${esc(node.window_scope)}</dd><dt>Publication</dt><dd>${esc(node.publication)}</dd>`:''}${node.input_type?`<dt>Record types</dt><dd>${esc(node.input_type)} → ${esc(node.output_type)}</dd>`:''}${node.requires?`<dt>Requires</dt><dd>${esc(node.requires.join(', '))}</dd>`:''}${profile?`<dt>Model profile</dt><dd>${esc(node.model)} · ${esc(profile.backend)}<br><span class="mono">${esc(profile.model)}</span></dd>`:''}${node.emission?`<dt>Emission</dt><dd>${esc(node.emission)}</dd><dt>State</dt><dd>${esc(node.retention)}</dd>`:''}</dl><details open><summary>${recorded?'Original recorded parameters · JSON':'Validated parameters'}</summary>${plan.spec.schema_version==='pipeline.v1'?`<p class="field-hint">${esc(historicalNote)}</p>`:''}<pre>${json(node.params)}</pre></details>${node.reference_binding?`<details><summary>Reference relation</summary><pre>${json(node.reference_binding)}</pre></details>`:''}<details><summary>Runtime binding${profile?' and model':''}</summary><pre>${json({binding:node.binding,...(profile?{model:profile}:{})})}</pre></details>`;
}

function changed(detach=true) {
  if (detach && !recorded) {
    $('example').value='__new__';
    $('example').querySelector('[value="__new__"]').textContent='New template · unsaved';
  }
  draftRevision++; validation=null; validatedText=''; clearError();
  notice('Draft changed. Validate again before execution. The displayed previous plan cannot be run.');
  controls(); renderFlow();
}

function loadExample(id) {
  const fresh=id==='__new__';
  const spec=structuredClone((examples.find(e=>e.id===id)??examples[0]).spec);
  if (fresh) {spec.steps=[];spec.right_source=null;spec.references=null;}
  $('example').querySelector('[value="__new__"]').textContent=fresh?'New template · unsaved':'New template';
  $('spec').value=JSON.stringify(spec,null,2); lastPlan=null; selected=null;
  changed(false); notice(fresh?'New template. Choose a source and add operators, then validate your draft.':'Edit this starting example to create a new template. Fake mode executes real operators with synthetic inference.');
  form.sync($('spec').value);
  cleanDraft=fresh?"":$("spec").value;
  renderNode();
}

async function validate() {
  if (recorded||replayOnly||loadingRecording) return;
  clearError(); validating=true; controls();
  const revision=draftRevision, text=$('spec').value;
  try {
    const spec=JSON.parse(text);
    const result=await request('/validate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({spec})});
    if (revision!==draftRevision) return;
    validation=result; lastPlan=result.plan; validatedText=text;
    notice(result.can_run?'Validated. The flow and bindings below are the exact plan that will execute.':result.reason);
    renderFlow();renderNode();
  } catch (e) {if(revision===draftRevision) {validation=null; error(e);notice('Validation failed. Nothing has executed.');}}
  finally {validating=false;controls();}
}

function receive(nextStore) {
  store=nextStore; state=store.project(); currentRunPlan=state.plan;
  renderRun();controls();
}

async function start() {
  if (recorded||replayOnly||loadingRecording||!validation || validatedText!==$('spec').value || active()) return;
  clearError();starting=true; controls();
  try {
    const snapshot=await request('/runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({validation_id:validation.validation_id,spec:JSON.parse($('spec').value)})});
    attach(snapshot); switchTab('processing');
    notice('Actual local ExecutionGraph execution. Select any logical node to inspect its events.');
    transport.listen();
  } catch(e) {error(e);}
  finally {starting=false;controls();}
}

function attach(snapshot) {
  transport?.dispose();resultKey='';
  recorded=false;
  transport=new PipelineTransport(snapshot,{update:receive,connection:text=>$('connection').textContent=text,error});
  receive(transport.store);
}

function showRecording(capture) {
  if (active()) throw new Error('Finish or cancel the active run before opening a recording.');
  if (!recorded) savedDraft=$('spec').value;
  transport?.dispose();recorded=true;resultKey='';selected=null;
  validation=null;validatedText='';lastPlan=capture.snapshot.plan;
  $('spec').value=JSON.stringify(capture.snapshot.plan.spec,null,2);
  if (form) {
    form.draft=null;$('schema-form').replaceChildren();
    $('form-status').textContent='Recorded specification is read-only. '+(capture.snapshot.plan.spec.schema_version==='pipeline.v1'?historicalNote:'Inspect the original JSON and recorded plan.');
  }
  clearError();
  $('recording-note').textContent=`${capture.title} · Recorded live execution. Display uses current operator terminology. JSON inspection and event exports preserve the original evidence. A separate v2 configuration is available for local execution.`;
  $('recording').value=recordingEntries.some(entry=>entry.capture_id===capture.capture_id)?capture.capture_id:'';
  $('connection').textContent='Browser-local playback · no inference';
  $('provenance').dataset.capture=capture.capture_id;
  transport=new RecordedPipelineTransport(capture,{
    update:receive,
    tick:(position,total)=>{
      $('recording-seek').value=total?String(position/total*1000):'1000';
      $('recording-seek').setAttribute('aria-valuetext',`${position.toFixed(2)} of ${total.toFixed(2)} seconds`);
      $('recording-clock').textContent=`${position.toFixed(2)} / ${total.toFixed(2)} s`;
    },
    status:()=>controls(),
  });
  transport.speed=Number($('recording-speed').value);
  transport.seek(0);
  switchTab('processing');
  recordingFeedback(`Loaded ${capture.title}: ${capture.snapshot.events.length} captured events. Press Play to watch it, or move the timeline to inspect captured results.`,'loaded');
  notice('Recorded execution loaded and paused at the beginning. Press Play or seek to inspect its captured outputs.');
  controls();
}

async function chooseRecording(id) {
  const entry=recordingEntries.find(entry=>entry.capture_id===id);
  if (!entry||active()) return;
  const revision=++recordingLoad;
  loadingRecording=true;controls();
  recordingFeedback(`Opening ${entry.title}…`,'loading');
  try {
    const capture=await fetchRecording(entry,recordingBase);
    if (revision===recordingLoad) showRecording(capture);
  } catch(e) {if(revision===recordingLoad) {error(e);recordingFeedback(`Could not open recording: ${e.message}`,'error');}}
  finally {if(revision===recordingLoad) {loadingRecording=false;controls();}}
}

function returnToEditor() {
  if (!recorded||replayOnly) return;
  ++recordingLoad;loadingRecording=false;
  transport?.dispose();transport=null;store=null;state=null;recorded=false;
  currentRunPlan=null;lastPlan=null;resultKey='';selected=null;
  $('execution-label').textContent='Run a validated pipeline to inspect actual execution.';
  $('connection').textContent='Not connected';$('run-totals').replaceChildren();
  $('progress').hidden=false;
  $('source-note').hidden=true;
  $('progress').firstElementChild.style.width='0%';
  $('results').innerHTML='<p class="empty">Run a validated pipeline to see its outputs.</p>';
  $('provenance').textContent='No run started.';
  $('report-summary').replaceChildren();$('report-steps').replaceChildren();$('report-plan').textContent='';
  $('recording').value='';$('spec').value=savedDraft??$('spec').value;
  $('recording-note').textContent='Inspect a saved run without inference. You can also open a downloaded recording locally.';
  recordingFeedback('','idle');
  form?.sync($('spec').value);changed(false);switchTab('configure');
  notice('Returned to the editable draft. Validate before executing; the recording has not changed.');
}

async function loadRecordings() {
  let manifest;
  if (replayOnly) {
    const url=new URL('./recordings/manifest.json',document.baseURI);
    const response=await fetch(url);
    if (!response.ok) throw new Error('Recording manifest is unavailable.');
    manifest=await response.json();recordingBase=new URL('./',url);
  } else {
    manifest=await request('/recordings');
    recordingBase=new URL('/recordings/',document.baseURI);
  }
  if (manifest.schema_version!=='pipeline.recordings.v1'||!Array.isArray(manifest.recordings)) throw new Error('Unsupported recording manifest.');
  recordingEntries=manifest.recordings;
  $('recording').innerHTML='<option value="">Choose a recording…</option>'+recordingEntries.map(entry=>`<option value="${esc(entry.capture_id)}">${esc(entry.title)}</option>`).join('');
  if (!recordingEntries.length) $('recording-note').textContent='No saved recordings are configured. Open a pipeline.recording.v1 JSON file to inspect it locally.';
  if (replayOnly&&recordingEntries.length) {
    $('recording').value=recordingEntries[0].capture_id;
    await chooseRecording(recordingEntries[0].capture_id);
  }
}

function renderRun() {
  if(!state) return;
  const fake=Object.values(state.plan.spec.models).some(m=>m.backend==='fake');
  const generative=Object.values(state.plan.spec.models).some(m=>m.backend==='generative');
  const embedding=Object.values(state.plan.spec.models).some(m=>m.backend==='embedding');
  const identityOnly=Object.values(state.plan.spec.models).some(m=>m.backend==='jev'&&m.verification==='model_identity');
  $('execution-label').textContent=`${recorded?'Recorded live execution · ':''}${fake?(generative?'Mixed inference · includes synthetic scores':'Fake inference · synthetic scores'):generative?'Generative inference · inspect model provenance':embedding?'Embedding inference · finite batch join':identityOnly?'Jev inference · model identity checked; weights not verified':'Jev inference · checkpoint verified before arrivals'} · run ${state.run_id.slice(0,8)} · event ${state.seq}`;
  const c=state.counts,source=state.plan.spec.source,total=(source.type!=='replay'?source.max_records:source.count)+(state.plan.spec.right_source?.count??0);
  const sourceState=state.sources?.[source.id]?.latest?.state??state.events.filter(e=>e.type==='source_status').at(-1)?.data.state;
  if(source.type!=='replay') $('execution-label').textContent+=` · ${state.plan.source_lifecycle==='continuous_until_cancelled'?'Continuous source · runs until cancelled':'Bounded source run'} · ${sourceState??'starting'}`;
  $('progress').hidden=source.type!=='replay' && !total;
  $('progress').firstElementChild.style.width=`${total?c.arrivals/total*100:100}%`;
  $('run-totals').innerHTML=`<span><strong>${c.arrivals}</strong> / ${total||"unbounded"} arrivals</span><span><strong>${c.decisions}</strong> decisions</span><span><strong>${c.ranking_updates}</strong> ranking changes</span><span><strong>${c.windows}</strong> windows</span><span class="${c.inference_errors?'error-text':''}"><strong>${c.inference_errors}</strong> inference errors</span>`;
  $('source-note').hidden=source.type==='replay';
  if (source.type==='rss') {
    const initial=state.sources?.[source.id]?.initial_snapshot??state.events.find(e=>e.type==='source_status' && e.data.state==='initial_snapshot')?.data;
    const latest=state.sources?.[source.id]?.latest??state.events.filter(e=>e.type==='source_status').at(-1)?.data;
    const history=!initial?'':initial.available===0?
      'The feed returned an empty initial snapshot (0 articles). ':
      initial.selected===0?`The feed supplied ${initial.available} articles, but initial history settings selected 0. `:
      `Initial snapshot: selected ${initial.selected} of ${initial.available} available articles; ${initial.skipped_history} excluded by history settings. `;
    const phase=state.status!=='running'?`Source ${state.status}.`:
      latest?.state==='waiting_for_poll'?`Waiting for unseen feed items; next check in ${latest.retry_in_s} seconds.`:
      latest?.state==='retrying'?'Feed request failed; retrying.':'Reading feed items.';
    const stats=state.sources?.[source.id]?.statistics;
    const totals=stats?` Polls: ${stats.poll_attempts} attempted, ${stats.poll_successes} succeeded, ${stats.poll_failures} failed. Received: ${stats.received_records}; repeated identities suppressed: ${stats.dedup_suppressed}; within-response duplicates: ${stats.within_response_duplicates}.`:'';
    $('source-note').textContent=history+phase+totals+' RSS contains the publisher’s current feed snapshot, not necessarily today’s articles. Event counts include multiple events per article.';
  }
  if (source.type==='jetstream') {
    const latest=state.sources?.[source.id]?.websocket??state.events.filter(e=>e.type==='source_status' && e.data.transport==='websocket').at(-1)?.data;
    const ignored=latest?.ignored;
    const connection=state.sources?.[source.id]?.connection?.state??state.events.filter(e=>e.type==='source_status' && ['connecting','connected','reconnecting','disconnected'].includes(e.data.state)).at(-1)?.data.state;
    $('source-note').textContent=`Live WebSocket · new text posts only. Updates and deletes do not revise prior results. ${state.status==='running'?`Connection: ${connection??'connecting'}.`:`Source ${state.status}.`}${latest?.cursor!==null&&latest?.cursor!==undefined?` Resume cursor: ${latest.cursor}.`:''}${ignored?` Ignored updates: ${ignored.update??0}; deletes: ${ignored.delete??0}.`:''} Event counts include multiple events per post.`;
  }
  if(state.errors.length) {
    const failure=state.errors.at(-1);
    error(new Error(`${state.status==='failed'?'Run failed':'Execution error'} · ${failure.step_id??'run'} · ${failure.data.error_code??failure.data.code??'operator error'}. Inspect the error events; outcomes are retained.`));
  }
  $('provenance').textContent=state.provenance?JSON.stringify(recorded?{playback:{execution:'recorded',inference_requests:0,launch_pins:transport.recording.launch_pins},captured_provenance:state.provenance}:state.provenance,null,2):recorded?'Seek or play past run_started to see the original model provenance.':'Waiting for run provenance. No arrivals are emitted until backend verification passes.';
  $("history-note").textContent=state.history?.truncated?`Inspection history truncated: ${state.history.expired} earlier events expired. Retained events #${state.history.first_seq}–#${state.seq} (${state.history.retained}). Counts and timings are cumulative; current rankings and active operator state are preserved. History exports include only this retained tail.`:`Inspection history: ${store.events.length} retained events. Server/browser limits are separate from source initial-import settings.`;
  renderInspector();renderResults();renderReport();
}

function eventDescription(event) {
  const d=event.data;
  if(d.outcome) return `${d.outcome}${typeof d.score==='number'?` · score ${modelScore(d.score)}`:''}${d.error_code?` · ${d.error_code}`:''}`;
  if(event.type==='article') return d.article.text.slice(0,95);
  if(event.type==='window'||event.type==='window_closed') return `${d.window_id} · ${d.count} inputs · ${d.reason}`;
  if(event.type==='ranking_update') return `${d.query_id} · revision ${d.revision} · ${d.items.length} retained`;
  if(d.code) return d.code;
  return JSON.stringify(d).slice(0,115);
}

function renderInspector() {
  const events=store?.forStep(selected)??[];
  const node=nodes(displayPlan()).find(n=>n.id===selected);
  $('inspector-title').textContent=selected?`Inspect · ${node?.op??'step'} · ${selected}`:'Step inspector';
  $('selection-note').textContent=selected??'';
  $('event-count').textContent=`${events.length} retained / ${state?.steps[selected]?.events??0} cumulative step events · ${state?.counts.arrivals??0} total arrivals`;
  $('event-table').hidden=inspector!=='events';$('input-list').hidden=inspector!=='inputs';
  $('event-table').innerHTML=events.length?`<table class="event-table"><thead><tr><th>SEQ / TIME</th><th>EVENT</th><th>EMITTED DATA</th></tr></thead><tbody>${events.slice(-200).reverse().map(e=>`<tr data-event="${e.seq}" data-step="${esc(e.step_id)}" tabindex="0" role="button" aria-label="Inspect event ${e.seq}"><td class="event-time">#${e.seq}<br>${e.elapsed_s.toFixed(3)} s</td><td><span class="event-type">${esc(e.type)}</span></td><td class="${e.data.outcome==='error'?'error-text':''}">${esc(eventDescription(e))}</td></tr>`).join('')}</tbody></table>`:'<p class="empty">No retained events for this step. Earlier events may have expired; cumulative step totals remain in the report.</p>';
  if (inspector==='inputs') {
    const inputs=store?.inputsForStep(selected)??[];
    $('input-list').innerHTML=(inputs.length>200?`<p class="field-hint">Showing the latest 200 of ${inputs.length} referenced inputs. Exports contain retained history only; older lineage may have expired.</p>`:'')+
      (inputs.length?inputs.slice(-200).map(row=>`<div class="input-item" data-article="${esc(row.id)}" tabindex="0" role="button"><small>${esc(row.id)}</small><p>${esc(row.text.length>500?row.text.slice(0,500)+'…':row.text)}</p></div>`).join(''):'<p class="empty">No input lineage has been emitted for this step yet.</p>');
  } else $('input-list').replaceChildren();
}

function renderResults() {
  const revisions=store.events.filter(e=>e.type==='ranking_update');
  const outputs=store.events.filter(e=>e.type==='output');
  const key=`${state.run_id}:${state.counts.ranking_updates}:${state.counts.windows}:${outputs.at(-1)?.seq??0}`;
  if(resultKey===key) return;
  resultKey=key;
  if(Object.keys(state.watchlists).length) {
    $('result-kind').textContent='sem_topk · landmark window · model score';
    $('results').innerHTML=Object.entries(state.watchlists).map(([step,queries])=>Object.entries(queries).map(([query,ranking])=>{
      const definition=state.plan.steps.find(s=>s.id===step)?.params.questions.find(q=>q.id===query);
      const history=revisions.filter(e=>e.step_id===step&&e.data.query_id===query);
      const previous=history.at(-2)?.data.items??[];
      const departures=previous.filter(p=>!ranking.items.some(x=>x.article_id===p.article_id));
      return `<p class="result-question">${esc(definition?.name??query)} <span class="mono">· REV ${ranking.revision}</span></p>${ranking.items.map(item=>{
        const old=previous.find(p=>p.article_id===item.article_id);
        const movement=!old?(state.history?.truncated?'Current ranking · earlier movement may have expired':'Entered watchlist'):old.rank!==item.rank?`Moved #${old.rank} → #${item.rank}`:'Retained';
        return `<div class="studio-rank ${!old?'entered':''}" data-article="${esc(item.article_id)}" tabindex="0" role="button"><span class="rank-number">${String(item.rank).padStart(2,'0')}</span><div><p class="result-text">${esc(state.articles[item.article_id]?.text??item.article_id)}</p><p class="movement">${esc(movement)}</p></div><span class="result-score">${modelScore(item.score)}</span></div>`;
      }).join('')}${departures.length?`<div class="result-ledger"><strong>Left in this update</strong>${departures.map(p=>`<button class="text-button" data-article="${esc(p.article_id)}">${esc(p.article_id)}</button> · previously #${p.rank}`).join('<br>')}</div>`:''}`;
    }).join('')).join('')+'<p class="result-note">Best matching since run start, without expiry. Scores answer the configured question; they are not calibrated confidence. Click an article for its full text.</p>';
  } else if(state.windows.length) {
    $('result-kind').textContent='sem_topk · closed windows';
    $('results').innerHTML=(state.windows.length>200?'<p class="field-hint">Showing the latest 200 windows. Exports include retained window events only.</p>':'')+state.windows.slice(-200).map((window,i)=>`<details class="window-result" ${i===Math.min(state.windows.length,200)-1?'open':''}><summary>${esc(window.window_id)} · ${window.count} inputs<span>${esc(window.reason)} · ${window.before_source_eof?'before EOF':'source finished'}</span></summary>${window.selected.map((item,rank)=>`<div class="window-selected"><small>#${rank+1} · score ${modelScore(item.probability)} · ${esc(item.input_id)}</small><p>${esc(item.text)}</p></div>`).join('')}<p class="result-note">Top-k processing ${duration(window.topk_processing_s)}. Full member IDs and arrival timings are in the window event.</p></details>`).join('');
  } else if(outputs.length) {
    $('result-kind').textContent='Emitted outputs';
    $('results').innerHTML=(outputs.length>200?'<p class="field-hint">Showing the latest 200 outputs. Exports include retained output events only.</p>':'')+outputs.slice(-200).map(e=>`<details class="window-result generic-output"><summary>#${e.seq} · ${esc(nodes(state.plan).find(n=>n.id===e.data.producer_step_id)?.op??'output')} · ${esc(e.data.producer_step_id)}<span>${esc(e.data.kind)}</span></summary><pre>${esc(JSON.stringify(e.data.value,null,2))}</pre></details>`).join('');
  } else {
    $('result-kind').textContent='Outputs';
    $('results').innerHTML='<p class="empty">No output has been emitted yet. Inspect a logical step for inputs, decisions and other typed events.</p>';
  }
}

function sample(value) {return value?`Mean ${duration(value.mean)}<br>${value.samples} samples · ${duration(value.min)}–${duration(value.max)}`:'Not emitted';}
function renderReport() {
  if(!state) return;
  $('report-history-note').textContent=state.history?.truncated?`History truncated: retaining ${state.history.retained} of ${state.seq} emitted events (#${state.history.first_seq}–#${state.seq}). Export contains this tail and truncation metadata. Counts and timings below are cumulative.`:`Complete inspection prefix: ${store.events.length} events retained.`;
  $('report-summary').innerHTML=`<span><strong>${esc(state.status)}</strong>run status</span><span><strong>${state.seq}</strong>events</span><span><strong>${state.counts.arrivals}</strong>arrivals</span><span><strong>${duration(state.elapsed_s)}</strong>end-to-end elapsed</span><span><strong>${state.counts.inference_errors}</strong>inference errors</span>`;
  $('report-steps').innerHTML=Object.entries(state.steps).map(([id,stats])=>`<tr><td>${esc(nodes(state.plan).find(n=>n.id===id)?.op??'run')} · ${esc(id)}</td><td>${Object.entries(stats.event_types).map(([key,n])=>`<span>${esc(key)} · ${n}</span>`).join('')||'No events'}</td><td>${sample(stats.timing.processing_s??stats.timing.topk_processing_s)}${!stats.timing.processing_s&&stats.timing.topk_processing_s?'<span class="muted">top-k processing only</span>':''}</td><td>${sample(stats.timing.arrival_to_emission_s)}</td></tr>`).join('');
  $('report-original-note').textContent=state.plan.spec.schema_version==='pipeline.v1'?historicalNote:'Original plan JSON, including its specification hash.';
  $('report-plan').textContent=JSON.stringify(state.plan,null,2);
}

function detail(title,body) {$('detail-title').textContent=title;$('detail-body').innerHTML=body;$('detail').showModal();}
function inspectEvent(sequence) {
  const event=store.events.find(e=>e.seq===Number(sequence));
  if(event) detail(`Event #${event.seq} · ${nodes(state.plan).find(n=>n.id===event.step_id)?.op??'run'} · ${event.step_id??'run'}`,`<p class="muted">Actual emitted payload. ${state.plan.spec.schema_version==='pipeline.v1'?esc(historicalNote):'No generated explanation.'}</p><pre>${json(event)}</pre>`);
}
function inspectArticle(id) {
  const row=state?.articles[id];
  if(row) detail(id,`<p class="full-text">${esc(row.text)}</p><pre>${json(row)}</pre>`);
}

document.querySelectorAll('[data-tab]').forEach(b=>b.addEventListener('click',()=>switchTab(b.dataset.tab)));
document.querySelectorAll('[data-inspect]').forEach(b=>b.addEventListener('click',()=>{inspector=b.dataset.inspect;document.querySelectorAll('[data-inspect]').forEach(x=>x.setAttribute('aria-selected',String(x===b)));renderInspector();}));
$('spec').addEventListener('input',()=>{changed();form.sync($('spec').value);});
document.querySelectorAll('[data-author]').forEach(button=>button.addEventListener('click',()=>{
  const view=button.dataset.author;
  document.querySelectorAll('[data-author]').forEach(b=>b.setAttribute('aria-selected',String(b===button)));
  $('author-form').hidden=view!=='form';$('author-json').hidden=view!=='json';
}));
$('example').addEventListener('change',()=>loadExample($('example').value));
$('validate').addEventListener('click',validate);$('run').addEventListener('click',start);
$('cancel').addEventListener('click',async()=>{try{await transport.cancel();notice('Run stopped. Its emitted prefix and errors remain inspectable.');}catch(e){error(e);}});
$('snapshot').addEventListener('click',async()=>{try{await transport.snapshot();notice(`Snapshot consistent through event ${store.seq}.`);}catch(e){error(e);}});
$('reconnect').addEventListener('click',()=>transport?.listen());
$('recording').addEventListener('change',()=>chooseRecording($('recording').value));
$('recording-file').addEventListener('change',async()=>{
  const file=$('recording-file').files[0];
  if (!file||active()) return;
  const revision=++recordingLoad;loadingRecording=true;controls();
  recordingFeedback(`Opening ${file.name}…`,'loading');
  try {
    const capture=await readRecording(await file.arrayBuffer());
    if(revision===recordingLoad) showRecording(capture);
  } catch(e) {if(revision===recordingLoad) {error(e);recordingFeedback(`Could not open ${file.name}: ${e.message}`,'error');}}
  finally {if(revision===recordingLoad) {loadingRecording=false;controls();}$('recording-file').value='';}
});
$('download-v2-config').addEventListener('click',()=>{
  if(!recorded || !state) return;
  const contents=JSON.stringify(configurationV2(state.plan.spec),null,2)+'\n';
  const url=URL.createObjectURL(new Blob([contents],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download='vectraflow-recorded-workflow.v2.json';link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
});
$('return-editor').addEventListener('click',returnToEditor);
$('play-recording').addEventListener('click',()=>{if(recorded) {transport.playing?transport.pause():transport.play();controls();}});
$('restart-recording').addEventListener('click',()=>{if(recorded) {transport.pause();transport.seek(0);}});
$('recording-speed').addEventListener('change',()=>{if(recorded) transport.setSpeed(Number($('recording-speed').value));});
$('recording-seek').addEventListener('input',()=>{if(recorded) transport.seek(Number($('recording-seek').value)/1000*transport.duration);});
$('flow').addEventListener('click',event=>{const node=event.target.closest('[data-node]');if(node){selected=node.dataset.node;renderFlow();renderNode();renderInspector();}});
document.addEventListener('click',event=>{const row=event.target.closest('[data-event]');const article=event.target.closest('[data-article]');if(row)inspectEvent(row.dataset.event);else if(article)inspectArticle(article.dataset.article);});
document.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){const row=event.target.closest('[data-event],[data-article]');if(row){event.preventDefault();row.click();}}});
$('detail-close').addEventListener('click',()=>$('detail').close());
let detailPointerStartedOutside=false;
function outsideDetail(event) {
  if(event.target!==$('detail')) return false;
  const bounds=$('detail').getBoundingClientRect();
  return event.clientX<bounds.left||event.clientX>bounds.right||event.clientY<bounds.top||event.clientY>bounds.bottom;
}
$('detail').addEventListener('pointerdown',event=>{detailPointerStartedOutside=outsideDetail(event);});
$('detail').addEventListener('click',event=>{
  if(detailPointerStartedOutside&&outsideDetail(event)) $('detail').close();
  detailPointerStartedOutside=false;
});
function downloadConfiguration() {
  try {
    const contents=writeConfiguration($('spec').value,configurationSchema);
    const url=URL.createObjectURL(new Blob([contents],{type:'application/json'}));
    const link=document.createElement('a');link.href=url;link.download='vectraflow-pipeline-config.json';link.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);cleanDraft=$('spec').value;
    $('config-feedback').textContent='Exported pipeline.v2 configuration. Validation is not required; execution history is excluded.';
  } catch(e) {error(e);$('config-feedback').textContent=e.message;}
}
$('export-config').addEventListener('click',downloadConfiguration);
$('import-config').addEventListener('click',()=>$('config-file').click());
$('config-file').addEventListener('change',async()=>{
  const file=$('config-file').files[0];
  if(!file||active()||recorded) return;
  const revision=draftRevision;
  try {
    if(file.size>5*1024*1024) throw new Error('Configuration file exceeds the 5 MiB import limit.');
    const draft=readConfiguration(await file.text(),configurationSchema);
    if(active()||recorded) return;
    if(revision!==draftRevision||$('spec').value!==cleanDraft) {
      if(!window.confirm('Replace your unsaved pipeline draft with this configuration?')) return;
    }
    $('spec').value=JSON.stringify(draft,null,2);lastPlan=null;selected=null;
    changed();form.sync($('spec').value);cleanDraft=$('spec').value;
    renderFlow();renderNode();
    $('config-feedback').textContent=`Imported ${file.name}. Validate to check the draft; the previous validated plan was cleared.`;
    notice('Configuration imported into the editor. Validate before running.');
  } catch(e) {error(e);$('config-feedback').textContent=e.message;}
  finally {$('config-file').value='';}
});
$('export').addEventListener('click',()=>{const url=URL.createObjectURL(new Blob([exportHistory(store)],{type:'application/x-ndjson'}));const link=document.createElement('a');link.href=url;link.download=`vectraflow-pipeline-${state.run_id}.ndjson`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});

async function initialize() {
  try {
    if (replayOnly) {
      document.body.classList.add('replay-only');
      document.title='VectraFlow · recorded pipelines';
      document.querySelector('.studio-heading h1').textContent='Inspect a recorded pipeline.';
      document.querySelector('.studio-intro').textContent='Replay genuine model execution. Inspect the validated plan, source lineage and actual operator outputs.';
      document.querySelector('.local-label').textContent='Recorded live execution';
      document.querySelector('.studio-footer>span:last-child').textContent='Browser-local playback · zero inference requests';
      $('backend-status').textContent='Static replay · no backend or model service required';
      $('watchlist-demo').hidden=false;
      await loadRecordings();controls();document.documentElement.dataset.ready='true';return;
    }
    examples=await request('/examples');catalog=await request('/catalog');
    const schema=await request('/schema');configurationSchema=schema;
    form=new SchemaForm($('schema-form'),$('form-status'),schema,catalog,text=>{
      $('spec').value=text;
      changed();
    });
    $('backend-status').textContent=`Fake inference available\n${catalog.live_configured?'Jev configured server-side':'Jev not configured · no fallback'}\n${catalog.generative_configured?'Generative backend configured server-side':'Generative backend not configured'}\n${catalog.embedding_configured?'Embedding backend configured server-side':'Embedding backend not configured'}`;
    $('example').innerHTML='<option value="__new__">New template</option>'+examples.map(e=>`<option value="${esc(e.id)}">${esc(e.label)}</option>`).join('');
    loadExample(examples[0].id);
    const retained=await request('/runs');
    const id=retained.active_run_id??retained.runs.at(-1)?.run_id;
    if(id) {
      const snapshot=await request(`/runs/${id}`);
      $('spec').value=JSON.stringify(snapshot.plan.spec,null,2);lastPlan=snapshot.plan;
      form.sync($('spec').value);
      $('example').value='__new__';
      $('example').querySelector('[value="__new__"]').textContent='New template · restored run';
      attach(snapshot);switchTab('processing');
      if(!snapshot.cleanup_complete) transport.listen();
      notice('Restored the retained run. Its events remain inspectable; validate before starting another run.');
    }
    try {await loadRecordings();} catch(e) {error(e);}
    controls();document.documentElement.dataset.ready='true';
  } catch(e) {error(e);notice('Start the local Studio service to load schemas and examples.');}
}
initialize();
