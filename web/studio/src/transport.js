import {parseSSE} from '/shared/transports/api.js';
import {PipelineStore} from './store.js';

export async function request(path, options={}) {
  const response = await fetch('/api' + path, options);
  const body = await response.json().catch(()=>({}));
  if (!response.ok) {
    const detail = body.detail;
    const error = new Error(typeof detail === 'string' ? detail : detail?.code ?? `HTTP ${response.status}`);
    error.details = detail?.errors ?? [];
    throw error;
  }
  return body;
}

export class PipelineTransport {
  constructor(snapshot, hooks) {this.store = new PipelineStore(snapshot); this.hooks = hooks; this.generation = 0; this.controller = null; this.updateTimer = null;}
  scheduleUpdate() {
    if (this.updateTimer!==null) return;
    this.updateTimer=setTimeout(()=>{this.updateTimer=null;this.flushUpdate();},100);
  }
  flushUpdate() {
    if (this.updateTimer!==null) {clearTimeout(this.updateTimer);this.updateTimer=null;}
    this.hooks.update(this.store);
  }
  async snapshot() {
    const snapshot = await request(`/runs/${this.store.runId}`);
    if (snapshot.seq >= this.store.seq) {this.store.replace(snapshot); this.flushUpdate();}
    return snapshot;
  }
  async cancel() {
    const snapshot = await request(`/runs/${this.store.runId}`, {method:'DELETE'});
    this.store.replace(snapshot); this.flushUpdate();
    this.dispose(); this.hooks.connection('Run stopped · cleanup complete');
  }
  async listen() {
    const generation = ++this.generation;
    this.controller?.abort();
    let attempts = 0;
    while (generation === this.generation) {
      this.controller = new AbortController();
      try {
        this.hooks.connection(attempts ? 'Reconnecting…' : 'Connecting…');
        const response = await fetch(`/api/runs/${this.store.runId}/events?after=${this.store.seq}`, {signal:this.controller.signal});
        if (!response.ok) throw new Error(`Event connection failed (${response.status}).`);
        this.hooks.connection('Connected · SSE');
        for await (const event of parseSSE(response.body)) {
          if (generation !== this.generation) return;
          if (event.schema_version === "pipeline.snapshot.v1") {
            if (event.seq >= this.store.seq) {this.store.replace(event); attempts=0; this.flushUpdate();this.hooks.connection("Connected · history expired; refreshed snapshot");}
          } else if (this.store.accept(event)) {attempts=0; this.scheduleUpdate();}
        }
        if (generation !== this.generation) return;
        this.flushUpdate();
        if (this.store.project().cleanup_complete) {this.hooks.connection('Complete · stream retained'); return;}
        throw new Error('Stream interrupted before cleanup completed.');
      } catch (error) {
        if (generation !== this.generation) return;
        this.flushUpdate();
        if (++attempts > 3) {this.hooks.connection('Disconnected · run may still be active'); this.hooks.error(error); return;}
        this.hooks.connection(`Reconnecting from event ${this.store.seq}…`);
        await new Promise(resolve=>setTimeout(resolve, attempts*500));
      }
    }
  }
  dispose() {++this.generation; this.controller?.abort();if(this.updateTimer!==null) clearTimeout(this.updateTimer);this.updateTimer=null;}
}
