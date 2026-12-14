import { EventStore, TERMINAL } from '../state.js';

export async function* parseSSE(stream) {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = '', data = [];
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      let end;
      while ((end = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, end).replace(/\r$/, '');
        buffer = buffer.slice(end + 1);
        if (!line) {
          if (data.length) yield JSON.parse(data.join('\n'));
          data = [];
        } else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
      }
      if (done) break;
    }
    if (buffer.trim() || data.length) throw new Error('Incomplete SSE frame; reconnecting from the last event.');
  } finally { reader.releaseLock(); }
}

// Opt-in development adapter. Its URL is the watchlist API, never a model URL.
// Pausing a connection does not pause server execution; no pause API is offered.
export class APITransport {
  constructor(baseUrl, hooks) {
    this.base = baseUrl.replace(/\/$/, '');
    this.hooks = hooks;
    this.store = null;
    this.controller = null;
    this.disposed = false;
  }

  async request(path, options = {}) {
    const response = await fetch(this.base + path, options);
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(typeof body.detail === 'string' ? body.detail : `API request failed (${response.status}).`);
    }
    return response.json();
  }

  async start(config) {
    this.disposed = false;
    const snapshot = await this.request('/runs', { method: 'POST',
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(config) });
    this.store = new EventStore(snapshot);
    this.hooks.reset(this.store);
    this.hooks.status('playing');
    this.listen();
  }

  async listen() {
    let attempts = 0, initial = true;
    while (!this.disposed) {
      this.controller = new AbortController();
      try {
        const after = initial ? 0 : this.store.snapshot.seq;
        initial = false;
        const response = await fetch(`${this.base}/runs/${this.store.snapshot.run_id}/events?after=${after}`,
          { signal: this.controller.signal });
        if (!response.ok) throw new Error(`Event connection failed (${response.status}).`);
        this.hooks.status('playing');
        for await (const event of parseSSE(response.body)) {
          if (this.disposed) return;
          if (this.store.accept(event)) {
            attempts = 0;
            this.hooks.event(event, this.store);
            this.hooks.tick(event.elapsed_s, null);
          }
        }
        if (TERMINAL.has(this.store.snapshot.status)) {
          this.hooks.status(this.store.snapshot.status);
          return;
        }
        throw new Error('Event connection closed before completion.');
      } catch (error) {
        if (this.disposed) return;
        if (TERMINAL.has(this.store.snapshot.status)) { this.hooks.status(this.store.snapshot.status); return; }
        if (++attempts > 3) { this.hooks.status('disconnected'); this.hooks.error(error); return; }
        this.hooks.status('reconnecting');
        await new Promise(resolve => setTimeout(resolve, attempts * 1000));
        try {
          const status = await this.request(`/runs/${this.store.snapshot.run_id}`);
          if (status.seq < this.store.snapshot.seq) throw new Error('API snapshot is behind the event stream.');
          // Catch up through events, rather than replacing state and dropping outcomes.
        } catch (snapshotError) { this.hooks.status('disconnected'); this.hooks.error(snapshotError); return; }
      }
    }
  }

  async cancel() {
    if (this.store && !TERMINAL.has(this.store.snapshot.status)) {
      this.hooks.status('cancelling');
      await this.request(`/runs/${this.store.snapshot.run_id}`, { method: 'DELETE' });
      // A finite catch-up stream preserves errors even if the original connection
      // is reconnecting. The reducer ignores duplicate frames from either stream.
      const response = await fetch(`${this.base}/runs/${this.store.snapshot.run_id}/events?after=${this.store.snapshot.seq}`);
      if (!response.ok) throw new Error('Run stopped, but its final events could not be retrieved.');
      for await (const event of parseSSE(response.body)) {
        if (this.store.accept(event)) this.hooks.event(event, this.store);
      }
      this.hooks.status(this.store.snapshot.status);
    }
  }

  async snapshot() { return this.request(`/runs/${this.store.snapshot.run_id}`); }
  dispose() { this.disposed = true; this.controller?.abort(); }
}
