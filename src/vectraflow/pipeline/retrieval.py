"""Reference binding and observations over maintained standing-prompt operators."""

import asyncio
from copy import deepcopy
import hashlib
import json
from string import Formatter
import time

from vectraflow.model.model import ModelType
from vectraflow.op import Op
from vectraflow.op.map import MapOp
from vectraflow.op.cts_filter.jev import CtsJevFilterOp
from vectraflow.op.cts_topk.jev import CtsJevTopKOp
from vectraflow.watchlist.engine import RunFailure
from .window_events import WindowEvents


def reference_ids(entries):
    return list(dict.fromkeys(f"{e['entity_id']}@{e['version']}" for e in entries))


class ReferenceStore:
    """Bounded side-input lifecycle; no decision or ranking algorithm."""

    def __init__(self, relation, step, clients, trace):
        self.relation, self.step, self.clients, self.trace = relation, step, clients, trace
        self.templates, self.active, self.entities, self.versions = {}, {}, {}, {}
        self.change_index = 0

    async def prepare(self):
        for intent in self.step.params.intents:
            started = time.monotonic()
            try:
                generator = MapOp(input_schema={'reference_schema': 'str', 'intent': 'str'},
                    output_schema={'template': 'str'}, model_type=ModelType.VLLM,
                    map_instruction_section=(
                        'Generate a single yes/no relevance question template for this intent and reference schema. '
                        'Return template as a string. Use every reference field as a literal {field} placeholder. '
                        'Use only declared fields, with no format specifications, conversions or attribute access. '
                        'Do not fill in entity values and do not add other braces.'),
                    tuple_batch_size=1, prompt_batch_size=1, enable_metrics=False,
                    model_client=self.clients[intent.template_model], strict_output=True)
                result = await generator.process([{'reference_schema': json.dumps(self.relation.fields, sort_keys=True),
                                                   'intent': intent.instruction}])
                template = result[0]['template']
                if not isinstance(template, str) or not template.strip() or len(template) > 2000:
                    raise ValueError('invalid reference template')
                parts = list(Formatter().parse(template))
                fields = [field for _, field, _, _ in parts if field is not None]
                if set(fields) != set(self.relation.fields) or any(
                    spec or conversion for _, _, spec, conversion in parts
                ):
                    raise ValueError('template must use exactly the declared fields')
                # Escaped literal braces are disallowed too: a generated template is a question plus field slots.
                if '{{' in template or '}}' in template:
                    raise ValueError('literal braces are unsupported')
                self.templates[intent.id] = template
                self.trace.emit('template_result', {'outcome': 'generated', 'intent_id': intent.id,
                    'reference_relation_id': self.relation.id, 'reference_schema': self.relation.fields,
                    'model_ref': intent.template_model, 'template': template,
                    'template_sha256': hashlib.sha256(template.encode()).hexdigest(),
                    'processing_s': time.monotonic() - started}, self.step.id)
            except BaseException as exc:
                cancelled = isinstance(exc, asyncio.CancelledError)
                self.trace.emit('template_result', {'outcome': 'cancelled' if cancelled else 'error',
                    'intent_id': intent.id, 'reference_relation_id': self.relation.id,
                    'error_code': 'cancelled' if cancelled else 'reference_template_failed',
                    'processing_s': time.monotonic() - started}, self.step.id)
                if cancelled:
                    raise
                raise RunFailure('reference_template_failed') from None
        for row in self.relation.rows:
            self.insert(row, [], None)

    def insert(self, row, input_ids, before_input):
        version = self.versions.get(row.id, 0) + 1
        entries = []
        for intent in self.step.params.intents:
            prompt = self.templates[intent.id].format_map({k: json.dumps(v, ensure_ascii=False) for k, v in row.value.items()})
            if len(prompt) > 8000:
                raise RunFailure('reference_binding_too_large')
            entries.append({'prompt_instance_id': f'{self.step.id}:{intent.id}:{row.id}:{version}',
                'intent_id': intent.id, 'entity_id': row.id, 'version': version,
                'reference_relation_id': self.relation.id, 'reference': deepcopy(row.value), 'prompt': prompt})
        self.versions[row.id] = version
        self.entities[row.id] = [e['prompt_instance_id'] for e in entries]
        self.active.update({e['prompt_instance_id']: e for e in entries})
        self.trace.emit('reference_change', {'change': 'insert', 'before_input': before_input,
            'input_ids': input_ids, 'reference_relation_id': self.relation.id,
            'reference_ids': reference_ids(entries), 'instances': entries,
            'active_entities': len(self.entities), 'active_prompts': len(self.active)}, self.step.id)

    def advance(self, ordinal, input_id):
        while self.change_index < len(self.relation.changes):
            change = self.relation.changes[self.change_index]
            if change.before_input > ordinal:
                break
            if change.op == 'insert':
                self.insert(change.row, [input_id], change.before_input)
            else:
                entries = [self.active.pop(key) for key in self.entities.pop(change.entity_id)]
                self.trace.emit('reference_change', {'change': 'remove', 'before_input': change.before_input,
                    'input_ids': [input_id], 'reference_relation_id': self.relation.id,
                    'reference_ids': reference_ids(entries), 'retired_prompt_instance_ids': [e['prompt_instance_id'] for e in entries],
                    'active_entities': len(self.entities), 'active_prompts': len(self.active)}, self.step.id)
            self.change_index += 1


def decision_client(client, trace, step, rows, entry):
    # Import lazily: runtime owns the adapter builders and shared observation client.
    from .runtime import TraceClient
    return TraceClient(client, trace, step.id,
        lambda: ([r['input_id'] for r in rows], [r['_arrival_monotonic_s'] for r in rows]),
        metadata={'reference_relation_id': entry['reference_relation_id'],
                  'reference_ids': reference_ids([entry]), 'intent_id': entry['intent_id'],
                  'prompt_instance_id': entry['prompt_instance_id']}, owns_client=False)


class TracedReferenceRoute(Op):
    """Publish all maintained per-prompt memberships, preserving overlap and input envelopes."""

    def __init__(self, store, step, client, trace, source, settings, fields):
        super().__init__(enable_metrics=False, instance_name=step.id)
        self.store, self.step, self.client, self.trace = store, step, client, trace
        self.source, self.settings, self.fields = source, settings, dict(fields)
        self.seen, self.emitted, self.rows, self.filters = [], [], [], {}
        self.error = None

    async def prepare(self):
        await self.store.prepare()

    def _get_batching_size(self):
        return 1

    def get_output_schema(self):
        return {**self.fields, 'reference_matches': 'array'}

    async def process(self, tuples):
        started = time.monotonic()
        ids = [r['input_id'] for r in tuples]
        try:
            if len(tuples) != 1:
                raise ValueError('reference routing requires one arrival')
            row = tuples[0]
            self.store.advance(len(self.seen), row['input_id'])
            # Entries are immutable after creation. Per-arrival snapshots prevent queued
            # downstream windows from observing future reference changes.
            catalog = tuple(self.store.active.values())
            self.filters = {key: op for key, op in self.filters.items() if key in self.store.active}
            self.rows[:] = tuples
            self.trace.emit('operator_input', {'input_ids': ids,
                'value': {k: row[k] for k in self.fields}}, self.step.id)
            matches, memberships = [], []
            for entry in catalog:
                key = entry['prompt_instance_id']
                if key not in self.filters:
                    self.filters[key] = CtsJevFilterOp(input_schema=self.fields,
                        values=[key], filter_instruction_template=[entry['prompt']],
                        threshold=self.step.params.threshold, text_fields=['text'], include_field_names=False,
                        prompt_batch_size=1, enable_metrics=False, strict_errors=True,
                        model_client=decision_client(self.client, self.trace, self.step, self.rows, entry))
                result = await self.filters[key].process(tuples)
                accepted = bool(result)
                memberships.append({'prompt_instance_id': key, 'entity_id': entry['entity_id'],
                                    'intent_id': entry['intent_id'], 'accepted': accepted})
                if accepted:
                    matches.append(entry)
            now = time.monotonic()
            public_matches = [{k: e[k] for k in ('prompt_instance_id', 'entity_id', 'intent_id', 'version')} for e in matches]
            value = {**{k: row[k] for k in self.fields}, 'reference_matches': public_matches}
            self.trace.emit('reference_routes', {'outcome': 'routed', 'input_ids': ids,
                'reference_relation_id': self.store.relation.id, 'reference_ids': reference_ids(catalog),
                'memberships': memberships, 'matches': public_matches, 'value': value,
                'processing_s': now - started, 'arrival_to_emission_s': now - row['_arrival_monotonic_s'],
                'before_source_eof': not self.source.finished}, self.step.id)
            self.seen.extend(ids)
            self.emitted.extend(ids)
            return [{**row, 'reference_matches': public_matches, '_reference_catalog': catalog,
                     '_reference_match_ids': frozenset(e['prompt_instance_id'] for e in matches)}]
        except BaseException as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            code = str(exc) if isinstance(exc, RunFailure) else 'reference_routing_failed'
            self.trace.emit('reference_routes', {'outcome': 'cancelled' if cancelled else 'error',
                'input_ids': ids, 'error_code': 'cancelled' if cancelled else code,
                'processing_s': time.monotonic() - started}, self.step.id)
            if cancelled:
                raise
            self.error = RunFailure(code)
            raise self.error from None


class TracedReferenceTopK(WindowEvents):
    """Observe maintained independent prompt heaps in bounded completed windows."""

    def __init__(self, store, step, client, trace, source, settings, window_id, max_window_size, fields):
        super().__init__(max_window_size)
        self.store, self.step, self.client, self.trace = store, step, client, trace
        self.source, self.settings, self.window_id, self.fields = source, settings, window_id, dict(fields)
        self.seen = []
        self.active_selectors = []

    def get_output_schema(self):
        return {'window_id': 'str', 'input_ids': 'array', 'rankings': 'array'}

    async def process(self, elements, context):
        if not elements:
            return None
        event = (await super().process(elements, context))[0]
        arrivals = event.pop('_arrivals')
        self.trace.emit('window_closed', event, self.window_id)
        catalog = elements[-1]['_reference_catalog']
        started = time.monotonic()
        rankings = []
        try:
            for entry in catalog:
                key = entry['prompt_instance_id']
                candidates = [r for r in elements if key in r['_reference_match_ids']]
                selector = CtsJevTopKOp(k=self.step.params.k, input_schema=self.fields,
                    values=[key], scoring_instruction_template=[entry['prompt']],
                    text_fields=['text'], include_field_names=False, prompt_batch_size=1,
                    enable_metrics=False, strict_errors=True,
                    model_client=decision_client(self.client, self.trace, self.step, candidates, entry))
                self.active_selectors.append(selector)
                try:
                    await selector.process(candidates)
                    # Collection, including ordering/ties, belongs to maintained heap code.
                    collected, _ = selector.collect_results(window_id=event['window_id'])
                    selected = [{**{k: row[k] for k in self.fields}, 'score': row['llm_score']}
                                for row in collected if row.get('input_id') is not None]
                    rankings.append({**entry, 'candidate_input_ids': [r['input_id'] for r in candidates],
                                     'selected': selected})
                finally:
                    selector.reset()
                    await selector.cleanup()
                    self.active_selectors.remove(selector)
            now = time.monotonic()
            event.update(type='reference_rankings', rankings=rankings,
                reference_relation_id=self.store.relation.id, reference_ids=reference_ids(catalog),
                processing_s=now - started, arrival_to_emission_s=[now - a for a in arrivals],
                before_source_eof=not self.source.finished)
            self.trace.emit('retrieval_result', {**event, 'outcome': 'ranked'}, self.step.id)
            self.seen.extend(event['input_ids'])
            return [event]
        except BaseException as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            self.trace.emit('retrieval_result', {'window_id': event['window_id'],
                'input_ids': event['input_ids'], 'outcome': 'cancelled' if cancelled else 'error',
                'error_code': 'cancelled' if cancelled else 'reference_topk_failed',
                'processing_s': time.monotonic() - started}, self.step.id)
            if cancelled:
                raise
            raise RunFailure('reference_topk_failed') from None
