// Configuration files are pipeline.v2 itself, never a run snapshot or wrapper.
const object=v=>v!==null&&typeof v==='object'&&!Array.isArray(v);
function alternatives(raw,schema) {
  if(raw.$ref) return alternatives(schema.$defs[raw.$ref.split('/').at(-1)],schema);
  if(raw.oneOf||raw.anyOf) return (raw.oneOf??raw.anyOf).flatMap(r=>alternatives(r,schema));
  return [raw];
}
function checkFields(value,rules,schema,path='$') {
  const choices=rules.flatMap(r=>alternatives(r,schema));
  if(Array.isArray(value)) {
    const items=choices.filter(r=>r.items).map(r=>r.items);
    if(items.length) value.forEach((v,i)=>checkFields(v,items,schema,`${path}[${i}]`));
  } else if(object(value)) {
    for(const [key,child] of Object.entries(value)) {
      const matches=choices.flatMap(r=>r.properties&&Object.hasOwn(r.properties,key)?[r.properties[key]]:
        Object.entries(r.patternProperties??{}).filter(([pattern])=>new RegExp(pattern).test(key)).map(([,v])=>v).concat(object(r.additionalProperties)?[r.additionalProperties]:[]));
      if(!matches.length) throw new Error(`Unsupported configuration field ${path}.${key}. Runtime state and credentials cannot be exported.`);
      checkFields(child,matches,schema,`${path}.${key}`);
    }
  }
}
export function readConfiguration(text,schema) {
  let draft;
  try {draft=JSON.parse(text);} catch {throw new Error('Malformed configuration JSON. The current draft has not changed.');}
  if(draft?.schema_version==='pipeline.v1') throw new Error('Convert historical pipeline.v1 authoring JSON first: python -m vectraflow.pipeline convert-v1 INPUT.json > OUTPUT.v2.json');
  if(!object(draft)||draft.schema_version!=='pipeline.v2') throw new Error('Expected a pipeline.v2 configuration, not execution history or a recording.');
  // Field allow-list only: missing fields, bounds and unsupported compositions
  // remain editable unvalidated drafts and go through ordinary API validation.
  checkFields(draft,[schema],schema);
  for(const source of [draft.source,draft.right_source]) if(typeof source?.url==='string') {
    let url;
    try {url=new URL(source.url);} catch {continue;} // Invalid URLs remain drafts.
    if(url.username||url.password||url.search||url.hash) throw new Error('Source URLs cannot contain credentials, query parameters or fragments.');
  }
  return draft;
}
export function writeConfiguration(text,schema) {return JSON.stringify(readConfiguration(text,schema),null,2)+'\n';}
