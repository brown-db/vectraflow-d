// Schedule original pipeline events. No scoring, ranking or operator execution.
import {PipelineStore} from './store.js';

export function validateRecording(value) {
  const snapshot=value?.snapshot, events=snapshot?.events;
  if (value?.schema_version!=='pipeline.recording.v1' || value.execution!=='recorded' ||
      value.original_execution!=='live' || value.can_execute_edited_spec!==false ||
      snapshot?.schema_version!=='pipeline.snapshot.v1' || snapshot.status!=='completed' ||
      snapshot.cleanup_complete!==true || snapshot.plan?.schema_version!=='pipeline.plan.v1' ||
      !Array.isArray(events) || !events.length || snapshot.seq!==events.length) {
    throw new Error('Choose a completed pipeline.recording.v1 capture. The older watchlist capture uses its own player.');
  }
  let previous=0;
  for (const [index,event] of events.entries()) {
    if (event.schema_version!=='pipeline.events.v1' || event.run_id!==snapshot.run_id || event.seq!==index+1 ||
        !Number.isFinite(event.elapsed_s) || event.elapsed_s<previous || !event.data ||
        !event.lineage || !Array.isArray(event.lineage.input_ids) || !event.timing) {
      throw new Error('The recording has an invalid event sequence, identity or timing.');
    }
    previous=event.elapsed_s;
  }
  if (!events.some(e=>e.type==='completed') || events.at(-1).type!=='cleanup_complete' ||
      events.some(e=>['failed','cancelled','operator_error'].includes(e.type)||e.data.outcome==='error') ||
      snapshot.errors?.length || snapshot.provenance?.synthetic_decisions!==false ||
      snapshot.provenance?.spec_sha256!==snapshot.plan.spec_sha256 ||
      Object.values(snapshot.plan.spec.models).some(m=>m.backend==='fake')) {
    throw new Error('The recording must contain a successful live execution with its original plan and provenance.');
  }
  // The same projection used by live Studio must reproduce the saved terminal state.
  const projected=new PipelineStore(snapshot).project();
  for (const [key,value] of Object.entries(snapshot.counts)) {
    if (projected.counts[key]!==value) throw new Error('Recording counts disagree with the captured events.');
  }
  return structuredClone(value);
}

export async function readRecording(bytes, expectedHash) {
  if (expectedHash) {
    if (!crypto.subtle) throw new Error('Checksum verification requires localhost or HTTPS.');
    const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
    if (hash!==expectedHash) throw new Error('Recording checksum does not match the manifest.');
  }
  return validateRecording(JSON.parse(new TextDecoder().decode(bytes)));
}

export async function fetchRecording(entry, base) {
  if (typeof entry.file!=='string' || !/^[a-z0-9_-]+\.json$/.test(entry.file)) throw new Error('Invalid recording filename.');
  const response=await fetch(new URL(entry.file,base));
  if (!response.ok) throw new Error('The recorded execution could not be loaded.');
  const bytes=await response.arrayBuffer();
  if (entry.bytes!==bytes.byteLength) throw new Error('Recording size does not match the manifest.');
  return readRecording(bytes,entry.sha256);
}

export class RecordedPipelineTransport {
  constructor(recording,hooks) {
    this.recording=recording;
    this.hooks=hooks;
    this.events=recording.snapshot.events;
    this.duration=this.events.at(-1).elapsed_s;
    this.position=0;this.speed=1;this.index=0;this.playing=false;this.frame=null;
  }

  seek(position) {
    if (!Number.isFinite(position)) throw new Error('Invalid playback position.');
    const resume=this.playing;
    this.pause(false);
    this.store=new PipelineStore({...this.recording.snapshot,seq:0,events:[]});
    this.index=0;
    this.advance(Math.max(0,Math.min(this.duration,position)));
    if (resume && this.position<this.duration) this.play();
  }

  advance(position) {
    this.position=Math.min(this.duration,position);
    while (this.index<this.events.length && this.events[this.index].elapsed_s<=this.position) {
      this.store.accept(this.events[this.index++]);
    }
    if (this.index===this.events.length) this.pause(false);
    this.hooks.update(this.store);
    this.hooks.tick(this.position,this.duration);
    this.hooks.status(this.index===this.events.length?'completed':this.playing?'playing':'paused');
  }

  play() {
    if (this.playing) return;
    if (!this.store || this.position>=this.duration) this.seek(0);
    this.playing=true;
    this.lastTick=performance.now();
    this.hooks.status('playing');
    const tick=now=>{
      if (!this.playing) return;
      const elapsed=(now-this.lastTick)/1000;
      this.lastTick=now;
      this.advance(this.position+elapsed*this.speed);
      if (this.playing) this.frame=requestAnimationFrame(tick);
    };
    this.frame=requestAnimationFrame(tick);
  }

  pause(notify=true) {
    this.playing=false;
    cancelAnimationFrame(this.frame);
    if (notify) this.hooks.status(this.position>=this.duration?'completed':'paused');
  }

  setSpeed(speed) {
    if (!Number.isFinite(speed)||speed<=0) throw new Error('Invalid playback speed.');
    if (this.playing) {
      const now=performance.now();
      this.advance(this.position+(now-this.lastTick)/1000*this.speed);
      this.lastTick=now;
    }
    this.speed=speed;
  }

  dispose() {this.pause(false);}
}
