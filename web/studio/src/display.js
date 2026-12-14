// Presentation only. Never pass a display node back to execution or rewrite evidence.
const legacyOps={cts_filter:'sem_filter',cts_topk:'sem_topk',cts_route:'cts_filter',cts_window_topk:'cts_topk'};
const labels={sem_filter:'Semantic filter',sem_map:'Semantic map',sem_group_by:'Dynamic semantic group-by',
  sem_window:'Semantic window',sem_agg:'Window aggregate',sem_join:'Finite semantic join',
  cts_filter:'Reference-bound continuous filter',cts_topk:'Reference-bound top-k · closed window'};
export const historicalNote='Original JSON retains pipeline.v1 names: fixed-question cts_filter/cts_topk correspond to sem_filter/sem_topk (landmark); reference cts_route/cts_window_topk correspond to cts_filter/cts_topk. Display labels use v2 terminology.';

export function operatorDisplay(spec,node) {
  if (!node || spec?.schema_version!=='pipeline.v1') return node;
  const op=legacyOps[node.op]??node.op;
  const scope=node.op==='cts_topk'?'landmark':['sem_topk','cts_window_topk'].includes(node.op)?'closed_window':null;
  if(op==='sem_topk') return {...node,op,label:`Semantic top-k · ${scope==='landmark'?'landmark window':'closed window'}`,
    window_scope:scope,publication:scope==='landmark'?'incremental_state':'window_close'};
  return labels[op]?{...node,op,label:labels[op],...(op==='cts_topk'?{window_scope:scope,publication:'window_close'}:{})}:node;
}

// A separate authoring draft for download. Raw plans, events and provenance stay intact.
export function configurationV2(spec) {
  if (!['pipeline.v1','pipeline.v2'].includes(spec?.schema_version)) throw new Error('Unsupported authoring specification version.');
  const result=structuredClone(spec);
  if(result.schema_version==='pipeline.v2') return result;
  result.steps=result.steps.map(step=>{
    const display=operatorDisplay(spec,step);
    if(!labels[display.op] && display.op!=='sem_topk') throw new Error('Unsupported historical authoring operator.');
    return {...step,op:display.op,params:{...step.params,
      ...(['sem_topk','cts_topk'].includes(display.op)?{scope:display.window_scope,publication:display.publication}:{})}};
  });
  result.schema_version='pipeline.v2';
  return result;
}
