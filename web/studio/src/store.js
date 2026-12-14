// Observation state only. Operators remain authoritative for every result.
export const TERMINAL = new Set(['completed', 'failed', 'cancelled']);
const copy = value => structuredClone(value);
const inference = new Set(['decision','map_result','aggregate_result','group_assignment','template_result','join_result']);
function addTiming(stats, event) {
  for (const [key, raw] of Object.entries(event.timing ?? event.data)) {
    if (!key.endsWith('_s')) continue;
    for (const value of Array.isArray(raw) ? raw : [raw]) {
      if (typeof value !== 'number' || !Number.isFinite(value)) continue;
      const s = stats[key] ??= {samples:0,min:value,max:value,mean:0};
      s.samples++; s.min=Math.min(s.min,value);s.max=Math.max(s.max,value);s.mean+=(value-s.mean)/s.samples;
    }
  }
}
export function summarizeTiming(events) {const stats={}; for(const event of events) addTiming(stats,event); return stats;}

export class PipelineStore {
  constructor(snapshot) { this.replace(snapshot); }
  replace(snapshot) {
    if (snapshot.schema_version !== 'pipeline.snapshot.v1') throw new Error('Unsupported snapshot version.');
    if (this.runId && snapshot.run_id !== this.runId) throw new Error('Snapshot belongs to another run.');
    const first=snapshot.events[0]?.seq ?? snapshot.seq+1;
    if (!Number.isInteger(snapshot.seq)||snapshot.seq<0 || first+snapshot.events.length-1!==snapshot.seq || (first>1&&!snapshot.history?.truncated)) throw new Error('Snapshot has an unexplained history gap.');
    this.runId=snapshot.run_id;this.plan=copy(snapshot.plan);
    this.limit=this.plan.spec.history?.browser_events??(snapshot.history?1000:Infinity);
    this.events=[];this.sequence=0;
    this.state={run_id:this.runId,plan:this.plan,seq:0,status:'created',cleanup_complete:false,
      articles:{},watchlists:{},windows:[],errors:[],provenance:null,sources:{},steps:{},
      counts:{arrivals:0,decisions:0,inference_errors:0,ranking_updates:0,windows:0},elapsed_s:0};
    for(const id of [this.plan.spec.source.id,...(this.plan.spec.right_source?[this.plan.spec.right_source.id]:[]),...this.plan.steps.map(s=>s.id),this.plan.spec.output.id]) this.state.steps[id]={events:0,event_types:{},timing:{}};
    if(snapshot.history && snapshot.seq>0) {
      for(const key of Object.keys(this.state)) if(!['plan','run_id','seq'].includes(key)&&snapshot[key]!==undefined) this.state[key]=copy(snapshot[key]);
      this.sequence=snapshot.seq;
      for(let i=0;i<snapshot.events.length;i++) {
        const e=snapshot.events[i];
        if(e.seq!==first+i||e.schema_version!=='pipeline.events.v1'||e.run_id!==this.runId) throw new Error('Invalid snapshot event sequence.');
      }
      this.events=copy(snapshot.events.slice(-this.limit));
      this.trim();
    } else for (const event of snapshot.events) this.accept(event);
    this.projection=null;
  }
  trim() {
    if(this.events.length>this.limit) this.events.splice(0,this.events.length-this.limit);
    const s=this.state;
    s.windows=s.windows.slice(-this.limit);s.errors=s.errors.slice(-this.limit);
    const pinned=new Set(Object.values(s.watchlists).flatMap(queries=>Object.values(queries).flatMap(r=>r.items.map(i=>i.article_id))));
    const recent=new Set(Object.keys(s.articles).slice(-this.limit));
    for(const id of Object.keys(s.articles)) if(!pinned.has(id)&&!recent.has(id)) delete s.articles[id];
  }
  accept(event) {
    if (event.schema_version !== 'pipeline.events.v1' || event.run_id !== this.runId) throw new Error('Event schema or run mismatch.');
    if (!Number.isInteger(event.seq) || event.seq < 1) throw new Error('Invalid event sequence.');
    if (event.seq<=this.sequence) return false;
    if (event.seq!==this.sequence+1) throw new Error('Missing event; reconnect from the last sequence.');
    const e=copy(event),s=this.state,d=e.data,kind=e.type;
    this.sequence=e.seq;this.events.push(e);s.elapsed_s=e.elapsed_s;
    if(kind==='run_started') {s.status='running';s.provenance=d;}
    else if(TERMINAL.has(kind)) s.status=kind;
    else if(kind==='cleanup_complete') s.cleanup_complete=true;
    else if(kind==='article') {s.articles[d.article.id]=d.article;s.counts.arrivals++;}
    else if(kind==='ranking_update') {for(const article of d.ranked_articles??[]) s.articles[article.id]=article;(s.watchlists[e.step_id]??={})[d.query_id]=d;s.counts.ranking_updates++;}
    else if(kind==='window') {s.windows.push({step_id:e.step_id,...d});s.counts.windows++;}
    else if(kind==='source_status') {
      const source=s.sources[e.step_id]??={};source.latest=d;
      if(d.statistics) source.statistics=copy(d.statistics);
      if(d.transport==='websocket') source.websocket=d;
      if(d.state==='initial_snapshot') source.initial_snapshot=d;
      if(['connecting','connected','reconnecting','disconnected'].includes(d.state)) source.connection=d;
    }
    if(kind==='decision') s.counts.decisions++;
    if(inference.has(kind)&&d.outcome==='error') s.counts.inference_errors++;
    if((kind==='aggregate_result'&&d.outcome==='generated')||(kind==='retrieval_result'&&d.outcome==='ranked')) s.counts.windows++;
    if(['operator_error','failed'].includes(kind)||d.outcome==='error') s.errors.push(e);
    if(s.steps[e.step_id]) {const step=s.steps[e.step_id];step.events++;step.event_types[kind]=(step.event_types[kind]??0)+1;addTiming(step.timing,e);}
    this.trim();this.projection=null;return true;
  }
  get seq() {return this.sequence;}
  project() {
    if(this.projection) return this.projection;
    this.projection={...this.state,seq:this.seq,events:this.events,history:{limit:this.limit,retained:this.events.length,expired:this.seq-this.events.length,first_seq:this.events[0]?.seq??this.seq+1,last_seq:this.seq,truncated:this.seq>this.events.length}};
    return this.projection;
  }
  forStep(id) {return this.events.filter(e=>e.step_id===id);}
  inputsForStep(id) {
    const ids=new Set(this.forStep(id).flatMap(e=>e.lineage?.input_ids??e.data.input_ids??(e.data.article_id?[e.data.article_id]:[])));
    return [...ids].map(id=>this.state.articles[id]??{id,text:'Input body has expired from retained inspection history.'});
  }
}

export function exportHistory(store) {
  const state=store.project();
  // A truncated tail is explicitly not a complete recording/replay capture.
  const header=state.history.truncated?[{schema_version:'pipeline.history.v1',run_id:store.runId,history:state.history,
    complete_recording:false,counts:state.counts,steps:state.steps,sources:state.sources,notice:'Retained inspection tail only. Earlier events have expired; statistics are cumulative.'}]:[];
  return [...header,...store.events].map(e=>JSON.stringify(e)).join('\n')+'\n';
}
