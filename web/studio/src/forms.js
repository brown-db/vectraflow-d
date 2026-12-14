// Authoring only: JSON Schema supplies fields and constraints, never execution.
const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const title = key => String(key).replaceAll('_', ' ').replace(/^./, c => c.toUpperCase());
const pathKey = path => path.join('.');
const element = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
};

export class SchemaForm {
  constructor(host, status, schema, catalog, onChange) {
    Object.assign(this, {host, status, schema, catalog, onChange, busy:false});
  }

  resolve(raw, value) {
    if (raw.$ref) {
      if (!raw.$ref.startsWith('#/$defs/')) throw new Error('Unsupported schema reference. Use JSON.');
      return this.resolve(this.schema.$defs[raw.$ref.slice(8)], value);
    }
    if (raw.discriminator) {
      const ref = raw.discriminator.mapping[value?.[raw.discriminator.propertyName]];
      if (!ref) throw new Error('Unknown operator type. Correct the JSON before using forms.');
      return this.resolve({$ref:ref}, value);
    }
    return raw;
  }

  propertyRule(schema, key) {
    if (schema.properties && Object.hasOwn(schema.properties,key)) return schema.properties[key];
    const matches = Object.entries(schema.patternProperties??{}).filter(([pattern])=>new RegExp(pattern).test(key));
    if (matches.length>1) throw new Error('Overlapping property schemas need JSON editing.');
    return matches[0]?.[1] ?? (object(schema.additionalProperties)?schema.additionalProperties:null);
  }

  alternative(schema, value) {
    const choices = schema.anyOf.filter(rule=>rule.type!=='null');
    return choices.find(rule=>{
      const s = this.resolve(rule,value);
      if (s.type==='object') return object(value);
      if (s.type==='array') return Array.isArray(value);
      if (s.type==='integer') return Number.isInteger(value);
      if (s.type==='number') return typeof value==='number';
      return typeof value===s.type;
    }) ?? choices[0];
  }

  seed(raw) {
    if (raw.discriminator) return this.seed({$ref:Object.values(raw.discriminator.mapping)[0]});
    const s = this.resolve(raw);
    if ('default' in s && s.default !== null) return structuredClone(s.default);
    if ('const' in s) return s.const;
    if (s.anyOf) return this.seed(s.anyOf.find(x=>x.type!=='null'));
    if (s.enum) return s.enum[0];
    if (s.type==='object') return Object.fromEntries((s.required??[]).map(k=>[k,this.seed(s.properties[k])]));
    if (s.type==='array') return Array.from({length:s.minItems??0},()=>this.seed(s.items));
    if (['integer','number'].includes(s.type)) return s.minimum??0;
    if (s.type==='boolean') return false;
    return '';
  }

  // Check renderability, not executable validity. Bounds, cross-field model rules,
  // source availability and composition support remain authoritative on the API.
  check(raw, value) {
    const s = this.resolve(raw, value);
    if (value === undefined) return;
    if (s.anyOf) {
      if (value===null && s.anyOf.some(x=>x.type==='null')) return;
      return this.check(this.alternative(s,value), value);
    }
    if ('const' in s && value!==s.const) throw new Error('Unsupported fixed value. Correct the JSON before using forms.');
    if (s.type==='object') {
      if (!object(value)) throw new Error('Expected an object. Correct the JSON before using forms.');
      for (const [key, child] of Object.entries(value)) {
        const rule = this.propertyRule(s,key);
        if (!rule) throw new Error(`Unsupported field “${key}”. Correct the JSON before using forms.`);
        this.check(rule, child);
      }
    } else if (s.type==='array') {
      if (!Array.isArray(value)) throw new Error('Expected a list. Correct the JSON before using forms.');
      value.forEach(child=>this.check(s.items,child));
    } else if (value!==null && s.type && typeof value!==(s.type==='integer'?'number':s.type==='number'?'number':s.type)) {
      throw new Error('A field has an incompatible JSON type. Correct it before using forms.');
    }
  }

  sync(text) {
    this.host.replaceChildren();
    try {
      const draft = JSON.parse(text);
      this.check(this.schema,draft);
      if (!object(draft) || !draft.source || !object(draft.models) || !Array.isArray(draft.steps) || !draft.output) {
        throw new Error('Complete the source, models, steps and output in JSON before using forms.');
      }
      // The catalog lists examples as well as open-ended record-chain rules.
      // Forms check renderability; API validation owns composition support.
      this.draft = draft;
      this.render();
      this.status.textContent='Forms and JSON share one draft. Validate to check all execution rules.';
    } catch (error) {
      this.draft = null;
      this.host.replaceChildren();
      this.status.textContent=error instanceof SyntaxError ? 'JSON is incomplete or malformed. Forms are unavailable until it parses.' : error.message;
    }
  }

  set(path, value, remove=false) {
    let parent = this.draft;
    for (const [index,key] of path.slice(0,-1).entries()) {
      if (parent[key]===undefined) parent[key]=typeof path[index+1]==='number'?[]:{};
      parent=parent[key];
    }
    if (remove) delete parent[path.at(-1)];
    else parent[path.at(-1)] = value;
    this.onChange(JSON.stringify(this.draft,null,2));
  }

  setBusy(busy) {
    this.busy = busy;
    this.host.querySelectorAll('fieldset').forEach(node=>node.disabled=busy);
  }

  render() {
    const expanded = new Map([...this.host.children].map(node=>[node.dataset.section,node.open]));
    const scrollTop = this.host.scrollTop;
    this.host.replaceChildren();
    for (const [key, raw] of Object.entries(this.schema.properties)) {
      if (key==='schema_version') continue;
      const group = element('details',undefined,'form-section');
      group.dataset.section=key;
      group.open = expanded.get(key) ?? (key==='source'||key==='steps');
      const summary=element('summary',title(key));
      summary.id=`${this.host.id||'schema-form'}-${key}-heading`;
      group.append(summary);
      const fields=this.field(raw,this.draft[key],[key],title(key),true);
      fields.classList.add('section-fields');
      fields.querySelector(':scope > legend')?.remove();
      fields.setAttribute('aria-labelledby',summary.id);
      group.append(fields);
      this.host.append(group);
    }
    this.setBusy(this.busy);
    this.host.scrollTop=scrollTop;
  }

  field(raw, value, path, label, required) {
    let s = this.resolve(raw,value);
    const box = element('fieldset',undefined,'schema-field');
    box.dataset.path=pathKey(path);
    const scalar=['string','integer','number','boolean'];
    const legend = element('legend',(scalar.includes(s.type)||s.anyOf?.some(rule=>scalar.includes(rule.type)))?(s.title??label):label);
    box.append(legend);
    if (path.length===2 && path[0]==='steps') {
      box.classList.add('operator-card');
      const family=this.catalog.operators[value?.op];
      const contract=family?.variants ? {...family,...family.variants[value?.params?.scope]} : family;
      if (contract) {
        const names={'article.v1':'Records','window.v1':'Windows','ranking_progress.v1':'Running rankings','window_selection.v1':'Selected window records','window_aggregate.v1':'Window summaries'};
        box.append(element('p',`${names[contract.input_type]??contract.input_type} → ${names[contract.output_type]??contract.output_type}`,'operator-ports'));
        box.append(element('p',contract.description??contract.emission,'operator-description'));
      }
    }
    if (s.description) box.append(element('p',s.description,'field-hint'));
    if (raw.discriminator) {
      const key=raw.discriminator.propertyName;
      const select=element('select'); select.dataset.variant=pathKey(path);
      for (const variant of Object.keys(raw.discriminator.mapping)) {
        const option=element('option',variant);option.value=variant;select.append(option);
      }
      select.value=value?.[key];
      select.addEventListener('change',()=>{
        const next=this.seed({$ref:raw.discriminator.mapping[select.value]});
        if (value?.id) next.id=value.id;
        if (value?.model) next.model=value.model;
        this.set(path,next);this.render();
      });
      box.append(select);
    }

    if (!required || s.anyOf?.some(x=>x.type==='null')) {
      const enabled = value!==undefined && value!==null;
      const toggle = element('input'); toggle.type='checkbox'; toggle.checked=enabled;
      toggle.dataset.optional=pathKey(path);
      const name = element('label',undefined,'optional-toggle');
      name.append(toggle,document.createTextNode(' Set value'));
      box.append(name);
      toggle.addEventListener('change',()=>{
        this.set(path,toggle.checked?this.seed(raw):null,!toggle.checked&&!required);
        this.render();
      });
      if (!enabled) {
        if ('default' in s && s.default!==null) box.append(element('small',`Default: ${s.default}`,'field-hint'));
        return box;
      }
    }
    if (s.anyOf) s=this.resolve(this.alternative(s,value),value);
    if ('const' in s) {
      box.append(element('span',String(s.const),'mono subtle'));
    } else if (s.type==='object') {
      if (s.properties) {
        for (const [key, rule] of Object.entries(s.properties)) box.append(this.field(rule,value?.[key],[...path,key],title(key),(s.required??[]).includes(key)));
      } else if (object(s.additionalProperties) || s.patternProperties) {
        for (const [key, child] of Object.entries(value??{})) box.append(this.field(this.propertyRule(s,key),child,[...path,key],key,true));
        box.append(element('p','Profile names are preserved. Use JSON to add or rename a model profile.','field-hint'));
      }
    } else if (s.type==='array') {
      const items = value??[];
      if (pathKey(path)==='steps' && !items.length) box.append(element('p','Add an operator to begin your pipeline. Validation checks the completed draft.','empty'));
      items.forEach((item,index)=>{
        const name = path.length===1 && path[0]==='steps' ? `${index+1}. ${this.catalog.operators[item.op]?.label??item.op} · ${item.id}` : `${label.endsWith('s')?label.slice(0,-1):label} ${index+1}`;
        const child = this.field(s.items,item,[...path,index],name,true);
        const isStep=pathKey(path)==='steps';
        const toolbar=element('div',undefined,isStep?'operator-toolbar':'item-toolbar');
        if (isStep) for (const [label,delta] of [['Move up',-1],['Move down',1]]) {
          const move=element('button',label,'button button-quiet');move.type='button';
          move.disabled=index+delta<0||index+delta>=items.length;
          move.dataset.move=String(delta);
          move.addEventListener('click',()=>{
            const next=[...items];[next[index],next[index+delta]]=[next[index+delta],next[index]];
            this.set(path,next);this.render();
            this.host.querySelector(`[data-path="steps.${index+delta}"] > legend`)?.scrollIntoView({block:'nearest'});
          });
          toolbar.append(move);
        }
        const remove=element('button',isStep?'Remove operator':'Remove item',isStep?'button button-quiet':'text-button');
        remove.type='button';remove.disabled=items.length<=(isStep?0:(s.minItems??0));
        remove.addEventListener('click',()=>{this.set(path,items.filter((_,i)=>i!==index));this.render();});
        toolbar.append(remove);
        if (isStep) child.insertBefore(toolbar,child.children[1]??null);
        else child.append(toolbar);
        box.append(child);
      });
      {
        const add = element('button',pathKey(path)==='steps'?'Add operator':'Add item','button button-quiet');add.type='button';add.disabled=items.length>=(s.maxItems??Infinity);
        add.dataset.add=pathKey(path);
        add.addEventListener('click',()=>{const next=this.seed(s.items);
          if (pathKey(path)==='steps') {
            let n=items.length+1;while(items.some(item=>item.id===`step_${n}`)) n++;
            next.id=`step_${n}`;next.model=Object.keys(this.draft.models)[0];
          }
          this.set(path,[...items,next]);this.render();});
        box.append(add);
      }
      if (pathKey(path)==='steps') box.append(element('p','Add, choose and reorder operators. Validate to check typed ports, parameters and model compatibility.','field-hint'));
    } else {
      let input;
      if (s.enum) {
        input=element('select');
        const blank=element('option','Choose a value');blank.value='';blank.disabled=true;input.append(blank);
        s.enum.forEach(v=>{const opt=element('option',String(v));opt.value=String(v);input.append(opt);});
        input.value=value??'';
      } else if (s.type==='boolean') {
        input=element('input');input.type='checkbox';input.checked=value===true;
      } else if (s.type==='string' && (s.maxLength??0)>=1000) {
        input=element('textarea');input.rows=3;input.value=value??'';
      } else {
        input=element('input');input.type=['number','integer'].includes(s.type)?'number':'text';input.value=value??'';
        if (input.type==='number') input.step=s.type==='integer'?'1':'any';
      }
      input.dataset.field=pathKey(path);input.setAttribute('aria-label',`${pathKey(path)} · ${label}`);
      input.required=required;
      for (const [rule, attr] of Object.entries({minimum:'min',maximum:'max',minLength:'minlength',maxLength:'maxlength',pattern:'pattern'})) {
        if (s[rule]!==undefined) input.setAttribute(attr,String(s[rule]));
      }
      input.addEventListener('input',()=>{
        const next = s.type==='boolean' ? input.checked : ['integer','number'].includes(s.type) ? (input.value===''||!Number.isFinite(input.valueAsNumber)?null:input.valueAsNumber) : input.value;
        this.set(path,next);
        input.setAttribute('aria-invalid',String(!input.checkValidity()));
      });
      box.append(input);
      const rules = ['minimum','maximum','minLength','maxLength'].filter(k=>s[k]!==undefined).map(k=>`${k}: ${s[k]}`);
      if (rules.length) box.append(element('small',rules.join(' · '),'field-hint'));
    }
    return box;
  }
}
