import { EventStore, VERSION, clone, initialSnapshot } from '../state.js';

export async function loadRecording(url = new URL('../data/capture.json', import.meta.url)) {
  const response = await fetch(url);
  if (!response.ok) throw new Error('The captured execution could not be loaded.');
  const bytes = await response.arrayBuffer();
  const capture = JSON.parse(new TextDecoder().decode(bytes));
  if (capture.schema_version !== VERSION || !capture.events.length) throw new Error('Unsupported recording.');
  let previous = -1;
  for (const item of capture.events) {
    if (!Number.isFinite(item.at_s) || item.at_s < previous) throw new Error('Invalid captured event order.');
    previous = item.at_s;
  }
  const hash = crypto.subtle ? [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))]
    .map(x => x.toString(16).padStart(2, '0')).join('') : null;
  return { capture, hash };
}

const uuid = () => crypto.randomUUID?.() ?? [...crypto.getRandomValues(new Uint8Array(16))]
  .map(x => x.toString(16).padStart(2, '0')).join('');

export class RecordedTransport {
  constructor(recording, hooks) {
    this.capture = recording.capture;
    this.hash = recording.hash;
    this.hooks = hooks;
    this.duration = this.capture.events.at(-1).at_s;
    this.speed = 4;
    this.position = 0;
    this.playing = false;
    this.store = null;
    this.frame = null;
    this.index = 0;
    this.lastTick = 0;
  }

  reset(position = 0) {
    this.pause(false);
    this.position = 0;
    this.index = 0;
    this.started = performance.now();
    const config = { ...clone(this.capture.config), mode: 'recorded', replay_speed: this.speed };
    this.store = new EventStore(initialSnapshot(config, this.capture.articles.length, uuid()));
    this.hooks.reset(this.store);
    this.emit('run_created', { config, total_articles: this.capture.articles.length });
    this.emit('run_started', { provenance: { ...clone(this.capture.provenance), execution: 'recorded',
      capture_sha256: this.hash, inference_requests_this_run: 0,
      timing: 'captured execution timings; playback timing is separate' } });
    if (position > 0) this.advance(position, true);
    this.hooks.status(this.position >= this.duration ? 'completed' : 'paused');
    this.hooks.tick(this.position, this.duration);
  }

  emit(type, data, quiet = false) {
    const event = { schema_version: VERSION, run_id: this.store.snapshot.run_id, mode: 'recorded',
      seq: this.store.snapshot.seq + 1, type, emitted_at: new Date().toISOString(),
      elapsed_s: (performance.now() - this.started) / 1000, data: clone(data) };
    this.store.accept(event);
    if (!quiet) this.hooks.event(event, this.store);
  }

  advance(position, quiet = false) {
    this.position = Math.min(this.duration, Math.max(0, position));
    while (this.index < this.capture.events.length && this.capture.events[this.index].at_s <= this.position) {
      const item = this.capture.events[this.index++];
      this.emit(item.type, { ...clone(item.data), captured_elapsed_s: item.at_s }, quiet);
    }
    if (this.index === this.capture.events.length && this.store.snapshot.status !== 'completed') {
      this.emit('completed', { counts: clone(this.store.snapshot.counts) }, quiet);
      this.pause(false);
      this.hooks.status('completed');
    }
    if (quiet) this.hooks.event(null, this.store);
  }

  play() {
    if (!this.store || this.position >= this.duration) this.reset();
    if (this.playing) return;
    this.playing = true;
    this.lastTick = performance.now();
    this.hooks.status('playing');
    const tick = now => {
      if (!this.playing) return;
      const delta = (now - this.lastTick) / 1000;
      this.lastTick = now;
      this.advance(this.position + delta * this.speed);
      this.hooks.tick(this.position, this.duration);
      if (this.playing) this.frame = requestAnimationFrame(tick);
    };
    this.frame = requestAnimationFrame(tick);
  }

  pause(notify = true) {
    this.playing = false;
    cancelAnimationFrame(this.frame);
    if (notify && this.store?.snapshot.status !== 'completed') this.hooks.status('paused');
  }

  setSpeed(speed) {
    if (!Number.isFinite(speed) || speed <= 0) throw new Error('Invalid playback speed.');
    if (this.playing) {
      const now = performance.now();
      this.advance(this.position + (now - this.lastTick) / 1000 * this.speed);
      this.lastTick = now;
    }
    this.speed = speed;
  }

  seek(position) {
    const resume = this.playing;
    this.reset(position);
    if (resume && position < this.duration) this.play();
  }

  dispose() { this.pause(false); }
}
