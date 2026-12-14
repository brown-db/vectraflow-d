import { EventStore, initialSnapshot, TERMINAL } from './state.js';
import { RecordedTransport, loadRecording } from './transports/recorded.js';

const $ = id => document.getElementById(id);
const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({ '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;' }[char]));
const time = seconds => `${String(Math.floor(Math.max(0, seconds) / 60)).padStart(2, '0')}:${String(Math.floor(Math.max(0, seconds) % 60)).padStart(2, '0')}`;
const date = value => new Date(`${value.slice(0, 10)}T12:00:00Z`).toLocaleDateString('en-GB', { day:'numeric', month:'short', year:'numeric', timeZone:'UTC' });
const shortDate = value => date(value).replace(' 2016', '');
const score = value => value == null ? '—' : value.toFixed(3);
const seconds = value => value == null ? 'Not captured' : `${value.toFixed(3)} s`;
let recording, transport, store, mode = 'recorded', playback = 'loading', filter = 'all', queryId, apiConfig;
const rows = new Map(), rankRows = new Map();
let lastRevision = -1;

function fail(error) {
  $('error-banner').textContent = error.message || 'The execution could not be displayed.';
  $('error-banner').hidden = false;
}

function query() { return store?.snapshot.config.questions.find(q => q.id === queryId); }
function apiActive() { return mode !== 'recorded' && transport?.store && !TERMINAL.has(transport.store.snapshot.status); }

function updateControls() {
  const isRecorded = mode === 'recorded';
  const active = apiActive();
  const labels = { ready:'Ready to replay · captured execution', playing:isRecorded ? 'Playing captured execution' : 'Server execution running',
    paused:'Playback paused · inspect any article', completed:'Replay complete · all articles processed',
    failed:'Run failed · inspect the recorded error events', cancelled:'Run cancelled · outcomes retained',
    reconnecting:'Reconnecting to the event stream…', disconnected:'Connection interrupted · server may still be running', cancelling:'Cancelling server execution…' };
  $('playback-status').textContent = labels[playback] || playback;
  $('play').disabled = playback === 'loading' || playback === 'starting' || playback === 'cancelling';
  $('play-label').textContent = isRecorded ? (playback === 'playing' ? 'Pause playback' : playback === 'completed' ? 'Replay' : playback === 'paused' ? 'Resume playback' : 'Start replay') : active ? 'Cancel run' : 'New API run';
  $('play').querySelector('.play-symbol').textContent = isRecorded ? (playback === 'playing' ? 'Ⅱ' : '▶') : active ? '■' : '▶';
  $('replay').disabled = !isRecorded || playback === 'loading';
  $('seek').disabled = !isRecorded || playback === 'loading';
  $('speed').disabled = !isRecorded && active;
  $('duration').hidden = !isRecorded;
  $('timeline-markers').hidden = !isRecorded;
  $('playback-note').textContent = isRecorded ? 'Playback can pause. The captured decisions stay unchanged.' : 'Server execution cannot pause or seek. Cancel to stop.';
  $('mode-label').innerHTML = `<span class="status-dot"></span> ${isRecorded ? 'Recorded execution' : mode === 'fake' ? 'Development fake · synthetic' : 'Live · local API'}`;
  $('mode-explanation').innerHTML = isRecorded ? 'Real model decisions.<br>Replayed entirely in your browser.' : mode === 'fake' ? 'Development transport test.<br>Scores have no semantic meaning.' : 'Actual model decisions.<br>One active local API run.';
  $('fixed-label').textContent = isRecorded ? 'FIXED IN THIS RECORDING' : 'FIXED FOR THIS RUN';
  $('footer-mode').textContent = isRecorded ? 'Static replay · zero inference requests' : mode === 'fake' ? 'Local development · synthetic decisions' : 'Live API · inference runs on the server';
  for (const id of ['api-name','api-question','api-k','api-threshold','api-mode','api-connect','recording-return']) $(id).disabled = Boolean(active || playback === 'starting');
}

function tick(position, duration) {
  $('clock').textContent = time(position);
  if (duration != null) {
    $('duration').textContent = ` / ${time(duration)}`;
    // An integer slider avoids browser float rounding dropping the last event.
    $('seek').value = position / duration * Number($('seek').max);
    $('seek').style.setProperty('--progress', `${position / duration * 100}%`);
    $('seek').setAttribute('aria-valuetext', `${time(position)} of ${time(duration)} captured execution`);
  }
}

function reset(nextStore) {
  store = nextStore;
  queryId = store.snapshot.config.questions[0].id;
  rows.clear(); rankRows.clear(); lastRevision = -1;
  $('article-feed').replaceChildren($('empty-stream'));
  $('empty-stream').hidden = false;
  $('watchlist').replaceChildren();
  $('error-banner').hidden = true;
  render();
}

const hooks = {
  reset,
  event(event, nextStore) { store = nextStore; render(event); },
  status(value) { playback = value; updateControls(); },
  tick,
  error: fail,
};

function articleState(id) {
  const decision = store.decision(id, queryId);
  const retained = store.snapshot.watchlists[queryId].items.find(x => x.article_id === id);
  if (decision?.outcome === 'error') return ['Decision failed', false, false];
  if (decision?.outcome === 'cancelled') return ['Decision interrupted', false, false];
  if (retained) return [`In watchlist · #${retained.rank}`, true, true];
  if (decision?.outcome === 'eligible') return ['Eligible · outside current top-k', true, false];
  if (decision?.outcome === 'ineligible') return ['Below score cutoff', false, false];
  return ['Awaiting decision', false, false];
}

function renderFeed(event) {
  const feed = $('article-feed');
  const scroll = feed.scrollTop;
  const follow = $('follow').checked;
  const articles = Object.values(store.snapshot.articles);
  let visible = 0;
  for (const article of articles) {
    let row = rows.get(article.id);
    if (!row) {
      row = document.createElement('button'); row.type = 'button';
      row.dataset.article = article.id;
      row.className = 'article-row';
      row.innerHTML = `<span class="article-meta"><span>${escape(shortDate(article.published_at))}</span><span class="article-id">${escape(article.id)}</span></span><span class="article-copy">${escape(article.text)}</span><span class="article-outcome"><span class="article-state"></span><span class="article-score"></span></span>`;
      row.addEventListener('click', () => inspectArticle(article.id));
      feed.prepend(row); rows.set(article.id, row);
      if (event?.type === 'article' && event.data.article.id === article.id) row.classList.add('new-arrival');
    }
    const [label, eligible, retained] = articleState(article.id);
    row.classList.toggle('eligible', eligible); row.classList.toggle('retained', retained);
    row.querySelector('.article-state').textContent = label;
    const decision = store.decision(article.id, queryId);
    row.querySelector('.article-score').textContent = decision?.score != null ? `score ${score(decision.score)}` : '—';
    row.setAttribute('aria-label', `${article.id}, ${label}. ${article.text.slice(0, 110)}`);
    row.hidden = filter === 'eligible' ? !eligible : filter === 'retained' ? !retained : false;
    if (!row.hidden) visible++;
  }
  if (event?.type === 'article' && follow) feed.scrollTop = 0;
  else feed.scrollTop = scroll;
  $('empty-stream').hidden = visible > 0;
  $('empty-stream').querySelector('h3').textContent = articles.length ? 'No articles in this view yet.' : 'The stream starts here.';
  $('empty-stream').querySelector('p').textContent = articles.length ? 'The article filter changes this view only. All arrivals and decisions remain in the event log.' : 'Start the replay to see news arrive and receive a model decision. The standing question stays active throughout.';
  $('stream-visible').textContent = articles.length ? `${visible} of ${articles.length} articles shown` : 'No articles yet';
  if (articles.length) $('stream-date').textContent = date(articles.at(-1).published_at);
}

function lastMovement(id) {
  const latest = store.changes.filter(x => x.queryId === queryId).at(-1);
  return latest?.entries.find(x => x.article_id === id);
}

function renderRanks(event) {
  const list = store.snapshot.watchlists[queryId];
  $('revision').textContent = `REV ${String(list.revision).padStart(2, '0')}`;
  const panel = $('watchlist');
  if (lastRevision === list.revision) return;
  const positions = new Map([...rankRows].map(([id, row]) => [id, row.getBoundingClientRect().top]));
  const activeIds = new Set(list.items.map(x => x.article_id));
  for (const [id, row] of rankRows) if (!activeIds.has(id)) { row.remove(); rankRows.delete(id); }
  panel.querySelectorAll('.rank-empty').forEach(x => x.remove());
  for (const item of list.items) {
    const article = store.snapshot.articles[item.article_id];
    let row = rankRows.get(item.article_id);
    const entered = !row;
    if (!row) {
      row = document.createElement('div'); row.className = 'rank-row'; row.dataset.rankArticle = item.article_id;
      row.innerHTML = '<span class="rank-number"></span><div><button class="rank-article" type="button"></button><div class="rank-meta"><span class="rank-date"></span><span class="rank-change"></span></div></div><div><div class="rank-score"></div><div class="rank-score-line"><span></span></div></div>';
      row.querySelector('button').addEventListener('click', () => inspectArticle(item.article_id));
      rankRows.set(item.article_id, row);
    }
    row.querySelector('.rank-number').textContent = String(item.rank).padStart(2, '0');
    row.querySelector('.rank-article').textContent = article.text;
    row.querySelector('.rank-article').setAttribute('aria-label', `Inspect watchlist rank ${item.rank}: ${article.text.slice(0, 100)}`);
    row.querySelector('.rank-date').textContent = shortDate(article.published_at);
    row.querySelector('.rank-score').textContent = score(item.score);
    row.querySelector('.rank-score-line').style.setProperty('--score', `${item.score * 100}%`);
    const movement = lastMovement(item.article_id);
    row.querySelector('.rank-change').textContent = movement?.type === 'entered' ? '↳ Entered watchlist' : movement?.type === 'moved' ? `#${movement.from} → #${item.rank}` : 'Retained';
    panel.append(row);
    if (event?.type === 'ranking_update' && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
      if (entered) { row.classList.remove('new-rank'); void row.offsetWidth; row.classList.add('new-rank'); }
      else if (positions.has(item.article_id)) {
        const offset = positions.get(item.article_id) - row.getBoundingClientRect().top;
        if (offset) row.animate([{ transform:`translateY(${offset}px)` }, { transform:'translateY(0)' }], { duration:400, easing:'ease-out' });
      }
    }
  }
  for (let i = list.items.length; i < store.snapshot.config.k; i++) {
    const empty = document.createElement('div'); empty.className = 'rank-row rank-empty';
    empty.innerHTML = `<span class="rank-number">${String(i + 1).padStart(2, '0')}</span><div><p>Awaiting an eligible article</p><small>A match can fill this position as news arrives.</small></div><span class="rank-score">—</span>`;
    panel.append(empty);
  }
  lastRevision = list.revision;
}

function renderChanges(event) {
  const changes = store.changes.filter(x => x.queryId === queryId);
  $('change-count').textContent = `${changes.length} ${changes.length === 1 ? 'update' : 'updates'}`;
  const html = [...changes].reverse().map(change => `<div class="change-entry ${event?.type === 'ranking_update' && event.seq === change.seq && change.entries.some(x => x.type === 'left') ? 'departed' : ''}"><span class="change-time">${time(change.at)}</span><div>${change.entries.map(entry => `<p class="${entry.type === 'left' ? 'left' : ''}"><button type="button" data-inspect="${escape(entry.article_id)}">${escape(entry.article_id)}</button> ${entry.type === 'entered' ? `entered at #${entry.rank}` : entry.type === 'left' ? `left the watchlist (was #${entry.rank})` : `moved #${entry.from} → #${entry.rank}`}</p>`).join('')}</div></div>`).join('');
  $('change-log').innerHTML = html || '<p class="muted">Actual entries, movements and departures will appear here.</p>';
  $('change-log').querySelectorAll('[data-inspect]').forEach(button => button.addEventListener('click', () => inspectArticle(button.dataset.inspect)));
  if (event?.type === 'ranking_update') {
    const latest = changes.at(-1);
    $('rank-announcement').textContent = `Watchlist revision ${latest.revision}. ${latest.entries.map(x => `${x.article_id} ${x.type}`).join('. ')}.`;
    $('change-log').scrollTop = 0;
  }
}

function renderEvents() {
  $('event-count').textContent = `${store.events.length} events`;
  $('download').disabled = !store.events.length;
  if (!$('event-log').open) return;
  $('event-rows').innerHTML = [...store.events].reverse().map(event => `<button type="button" class="event-row" data-event="${event.seq}"><span>${String(event.seq).padStart(3, '0')}</span><span>${escape(event.type)}</span><span>${escape(event.data.article_id ?? event.data.article?.id ?? event.data.query_id ?? 'run')}</span><span>${time(event.data.captured_elapsed_s ?? event.elapsed_s)}</span></button>`).join('');
  $('event-rows').querySelectorAll('[data-event]').forEach(button => button.addEventListener('click', () => inspectEvent(Number(button.dataset.event))));
}

function renderProvenance() {
  const provenance = store?.snapshot.provenance ?? recording?.capture.provenance;
  if (!provenance) return;
  const values = [ ['Execution', mode === 'recorded' ? 'Recorded · browser-local playback · no inference requests' : mode === 'fake' ? 'Development fake · synthetic decisions' : 'Live execution via local API'],
    ['Capture', provenance.capture_id ?? 'Current API run'], ['Model', provenance.model ?? 'Not reported'],
    ['Checkpoint', provenance.checkpoint ?? 'No model checkpoint (development fake)'],
    ['Serving revision', provenance.runtime_revision ?? 'Not reported'],
    ['Recording source SHA256', provenance.source_sha256 ?? 'Not a captured source'],
    [mode === 'recorded' ? 'Recording SHA256' : 'Input SHA256', mode === 'recorded' ? provenance.capture_sha256 ?? recording?.hash ?? 'Not available' : provenance.input_sha256 ?? 'Not reported'],
    ['Original execution', provenance.original_execution ? `${provenance.original_execution.inputs} articles, ${provenance.original_execution.requests} calls across two queries, ${provenance.original_execution.errors} inference errors` : 'See current run statistics'],
    ['Retention', 'Best matching since run start. No expiry or novelty guarantee.'] ];
  $('provenance-fields').innerHTML = values.map(([key, value]) => `<dt>${escape(key)}</dt><dd>${escape(value)}</dd>`).join('');
  $('provenance-note').textContent = mode === 'recorded' ? 'The source execution monitored Cuba and NATO; this public recording shows the Cuba query. Timings cover the original two-query batch. No per-article explanation was captured, and none is generated here.' : mode === 'fake' ? 'Development-only synthetic model answers. The actual VectraFlow graph runs, but these scores have no semantic meaning.' : 'This run uses the configured server-side Jev provider. Timings belong to this execution. No model explanation is generated by the frontend.';
}

function render(event) {
  if (!store) return;
  const s = store.snapshot;
  $('standing-question').textContent = query().question.split('\n')[0];
  $('criteria-text').textContent = query().question.split('\n').slice(1).join('\n');
  $('parameter-k').textContent = s.config.k;
  $('parameter-threshold').textContent = s.config.eligibility_threshold.toFixed(2);
  $('count-arrivals').textContent = s.counts.arrivals;
  $('total-articles').textContent = s.total_articles;
  $('count-decisions').textContent = s.counts.decisions;
  $('count-updates').textContent = s.counts.ranking_updates;
  $('count-replacements').textContent = store.changes.filter(x => x.entries.some(e => e.type === 'left')).length;
  renderFeed(event); renderRanks(event); renderChanges(event); renderEvents(); renderProvenance();
  if (event?.type === 'failed') fail(new Error(`Execution failed: ${event.data.code ?? 'see decision events'}. Prior outcomes remain available.`));
}

function inspectArticle(id) {
  const article = store.snapshot.articles[id];
  if (!article) return;
  const d = store.decision(id, queryId);
  $('inspector-category').textContent = mode === 'recorded' ? 'ARTICLE & CAPTURED OUTCOME' : 'ARTICLE & CURRENT RUN OUTCOME';
  $('inspector-title').textContent = `${id} · ${date(article.published_at)}`;
  const label = articleState(id)[0];
  const decisionEvent = [...store.events].reverse().find(e => e.type === 'decision' && e.data.article_id === id && e.data.query_id === queryId);
  $('inspector-body').innerHTML = `<p class="full-article">${escape(article.text)}</p><dl><dt>Current status</dt><dd>${escape(label)}</dd><dt>Model relevance score</dt><dd>${score(d?.score)}</dd><dt>Eligibility cutoff</dt><dd>${store.snapshot.config.eligibility_threshold.toFixed(2)}</dd><dt>Processing</dt><dd>${seconds(d?.processing_s)}</dd><dt>Arrival → emission</dt><dd>${seconds(d?.arrival_to_emission_s)}</dd><dt>Request duration</dt><dd>${seconds(d?.request_s)}</dd></dl><p class="muted">${escape(d?.timing_scope ?? 'No decision has been emitted for this article yet.')}<br>These are ${mode === 'recorded' ? 'original captured' : 'current run'} timings. No model explanation was captured or generated. A score is not calibrated confidence.</p>${decisionEvent ? `<details><summary>Inspect the decision event · #${decisionEvent.seq}</summary><pre>${escape(JSON.stringify(decisionEvent, null, 2))}</pre></details>` : ''}`;
  $('inspector').showModal();
}

function inspectEvent(sequence) {
  const event = store.events.find(e => e.seq === sequence);
  $('inspector-category').textContent = 'PROTOCOL EVENT · WATCHLIST.V1';
  $('inspector-title').textContent = `#${sequence} · ${event.type}`;
  $('inspector-body').innerHTML = `<p class="muted">This is the emitted event, without a generated explanation.</p><pre>${escape(JSON.stringify(event, null, 2))}</pre>`;
  $('inspector').showModal();
}

async function startAPI() {
  if (apiActive()) return;
  const { APITransport } = await import('./transports/api.js');
  transport.dispose(); mode = $('api-mode').value;
  transport = new APITransport(apiConfig.apiBaseUrl, hooks);
  playback = 'starting'; updateControls();
  try {
    await transport.start({ mode, questions:[{ id:'cuba-us', name:$('api-name').value, question:$('api-question').value }],
      k:Number($('api-k').value), eligibility_threshold:Number($('api-threshold').value), replay_speed:Number($('speed').value) });
  } catch (error) { fail(error); playback = 'failed'; updateControls(); }
}

function useRecording() {
  if (apiActive()) { fail(new Error('Cancel the current API run before returning to browser playback.')); return; }
  transport?.dispose(); mode = 'recorded';
  transport = new RecordedTransport(recording, hooks);
  transport.speed = Number($('speed').value);
  reset(new EventStore(initialSnapshot({ ...recording.capture.config, mode, replay_speed:transport.speed }, recording.capture.articles.length, 'preview')));
  playback = 'ready'; updateControls(); tick(0, transport.duration);
}

$('play').addEventListener('click', async () => {
  try {
    if (mode !== 'recorded') { if (apiActive()) await transport.cancel(); else await startAPI(); }
    else if (transport.playing) transport.pause(); else transport.play();
  } catch (error) { fail(error); }
});
$('replay').addEventListener('click', () => { transport.reset(); transport.play(); });
$('speed').addEventListener('change', () => { if (mode === 'recorded') transport.setSpeed(Number($('speed').value)); });
const seekPosition = () => Number($('seek').value) / Number($('seek').max) * transport.duration;
$('seek').addEventListener('change', () => { if (mode === 'recorded') transport.seek(seekPosition()); });
$('seek').addEventListener('input', () => { $('clock').textContent = time(seekPosition()); });
document.querySelectorAll('[data-filter]').forEach(button => button.addEventListener('click', () => {
  filter = button.dataset.filter;
  document.querySelectorAll('[data-filter]').forEach(item => item.setAttribute('aria-pressed', String(item === button)));
  renderFeed();
}));
$('criteria-button').addEventListener('click', () => {
  $('criteria').hidden = !$('criteria').hidden;
  $('criteria-button').setAttribute('aria-expanded', String(!$('criteria').hidden));
});
$('inspector-close').addEventListener('click', () => $('inspector').close());
$('inspector').addEventListener('click', event => { if (event.target === $('inspector')) {
  const rect = $('inspector').getBoundingClientRect();
  if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) $('inspector').close();
} });
$('event-log').addEventListener('toggle', renderEvents);
$('download').addEventListener('click', () => {
  const blob = new Blob([store.events.map(e => JSON.stringify(e)).join('\n') + '\n'], { type:'application/x-ndjson' });
  const url = URL.createObjectURL(blob), link = document.createElement('a');
  link.href = url; link.download = `vectraflow-${store.snapshot.mode}-${store.snapshot.run_id}.ndjson`; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
$('api-connect').addEventListener('click', startAPI);
$('recording-return').addEventListener('click', useRecording);

async function initialize() {
  try {
    recording = await loadRecording();
    $('api-question').value = recording.capture.config.questions[0].question;
    useRecording();
    $('timeline-markers').innerHTML = recording.capture.events.filter(x => x.type === 'ranking_update')
      .map(x => `<span class="update-tick" style="left:${x.at_s / transport.duration * 100}%" title="Watchlist revision ${x.data.revision} at ${time(x.at_s)}"></span>`).join('');
    const local = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
    const response = await fetch(new URL('./frontend-config.json', import.meta.url));
    apiConfig = response.ok ? await response.json() : {};
    if (local && apiConfig.developmentApi) $('development').hidden = false;
  } catch (error) { fail(error); $('play-label').textContent = 'Recording unavailable'; }
}
initialize();
