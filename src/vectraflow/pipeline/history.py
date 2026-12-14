"""Bounded inspection tails and cumulative observation state, never operator state."""
from collections import OrderedDict
from copy import deepcopy
import hashlib
import json

INFERENCE = {'decision', 'map_result', 'aggregate_result', 'group_assignment', 'template_result', 'join_result'}
TERMINAL = {'completed', 'failed', 'cancelled'}


class IdentitySequence:
    """Constant-space ordered accounting; retain no input identities."""
    def __init__(self):
        self.count = 0
        self.digest = hashlib.sha256()

    def append(self, value):
        encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
        self.digest.update(len(encoded).to_bytes(8, 'big') + encoded)
        self.count += 1

    def extend(self, values):
        for value in values:
            self.append(value)

    def __len__(self):
        return self.count

    def __eq__(self, other):
        if not isinstance(other, IdentitySequence):
            sequence = IdentitySequence()
            sequence.extend(other)
            other = sequence
        return self.count == other.count and self.digest.digest() == other.digest.digest()


def prune_articles(articles, watchlists, limit):
    pinned = {item['article_id'] for queries in watchlists.values()
              for ranking in queries.values() for item in ranking.get('items', [])}
    recent = set(list(articles)[-limit:])
    for identity in list(articles):
        if identity not in recent and identity not in pinned:
            del articles[identity]


class History:
    def __init__(self, plan, limit=None):
        self.plan = deepcopy(plan)
        self.limit = limit or plan['spec'].get('history', {}).get('server_events', 2000)
        self.events, self.seq = [], 0
        ids = [plan['spec']['source']['id'],
               *([plan['spec']['right_source']['id']] if plan['spec'].get('right_source') else []),
               *(s['id'] for s in plan['steps']), plan['spec']['output']['id']]
        self.state = dict(status='created', cleanup_complete=False, articles=OrderedDict(),
                          watchlists={}, windows=[], errors=[], provenance=None, sources={},
                          steps={identity: dict(events=0, event_types={}, timing={}) for identity in ids},
                          counts=dict(arrivals=0, decisions=0, inference_errors=0, ranking_updates=0, windows=0),
                          elapsed_s=0)

    def accept(self, event):
        if event['seq'] != self.seq + 1:
            raise ValueError('invalid internal event sequence')
        self.seq = event['seq']
        self.events.append(deepcopy(event))
        del self.events[:-self.limit]
        state, data, kind = self.state, event['data'], event['type']
        state['elapsed_s'] = event['elapsed_s']
        if kind == 'run_started':
            state.update(status='running', provenance=deepcopy(data))
        elif kind in TERMINAL:
            state['status'] = kind
        elif kind == 'cleanup_complete':
            state['cleanup_complete'] = True
        elif kind == 'article':
            state['articles'][data['article']['id']] = deepcopy(data['article'])
            state['counts']['arrivals'] += 1
        elif kind == 'ranking_update':
            for article in data.get('ranked_articles', []):
                state['articles'][article['id']] = deepcopy(article)
            state['watchlists'].setdefault(event['step_id'], {})[data['query_id']] = deepcopy(data)
            state['counts']['ranking_updates'] += 1
        elif kind == 'window':
            state['windows'].append({'step_id': event['step_id'], **deepcopy(data)})
            del state['windows'][:-self.limit]
            state['counts']['windows'] += 1
        elif kind == 'source_status':
            source = state['sources'].setdefault(event['step_id'], {})
            source['latest'] = deepcopy(data)
            if 'statistics' in data:
                source['statistics'] = deepcopy(data['statistics'])
            if data.get('transport') == 'websocket':
                source['websocket'] = deepcopy(data)
            if data.get('state') == 'initial_snapshot':
                source['initial_snapshot'] = deepcopy(data)
            if data.get('state') in {'connecting', 'connected', 'reconnecting', 'disconnected'}:
                source['connection'] = deepcopy(data)
        if kind == 'decision':
            state['counts']['decisions'] += 1
        if kind in INFERENCE and data.get('outcome') == 'error':
            state['counts']['inference_errors'] += 1
        if (kind == 'aggregate_result' and data.get('outcome') == 'generated') or (kind == 'retrieval_result' and data.get('outcome') == 'ranked'):
            state['counts']['windows'] += 1
        if kind in {'operator_error', 'failed'} or data.get('outcome') == 'error':
            state['errors'].append(deepcopy(event))
            del state['errors'][:-self.limit]
        prune_articles(state['articles'], state['watchlists'], self.limit)
        if event['step_id'] in state['steps']:
            step = state['steps'][event['step_id']]
            step['events'] += 1
            step['event_types'][kind] = step['event_types'].get(kind, 0) + 1
            for name, raw in event.get('timing', data).items():
                if not name.endswith('_s'):
                    continue
                for value in raw if isinstance(raw, list) else [raw]:
                    if not isinstance(value, (int, float)) or isinstance(value, bool):
                        continue
                    stats = step['timing'].setdefault(name, dict(samples=0, min=value, max=value, mean=0))
                    stats['samples'] += 1
                    stats['min'], stats['max'] = min(stats['min'], value), max(stats['max'], value)
                    stats['mean'] += (value - stats['mean']) / stats['samples']

    def metadata(self):
        return dict(limit=self.limit, retained=len(self.events), expired=self.seq-len(self.events),
                    first_seq=self.events[0]['seq'] if self.events else self.seq+1,
                    last_seq=self.seq, truncated=self.seq > len(self.events))

    def snapshot(self, run_id):
        return {'schema_version': 'pipeline.snapshot.v1', 'run_id': run_id,
                'seq': self.seq, 'plan': deepcopy(self.plan), 'events': deepcopy(self.events),
                'history': self.metadata(), **deepcopy(self.state)}


class TailList(list):
    """List-compatible diagnostic tail; never used for algorithm input buffers."""
    def __init__(self, values=(), *, limit):
        self.limit = limit
        super().__init__(values)
        del self[:-limit]

    def append(self, value):
        super().append(value)
        del self[:-self.limit]

    def extend(self, values):
        for value in values:
            self.append(value)


def bound_observations(objects, limit):
    """Bound adapter accounting and native diagnostic copies, leaving heaps alone.

    Window-local selectors reset at each window and must keep all scores until
    that window publishes. Only persistent selectors are passed by the caller.
    """
    visited = set()
    for obj in objects:
        if id(obj) in visited:
            continue
        visited.add(id(obj))
        for name in ('seen', 'emitted'):
            values = getattr(obj, name, None)
            if isinstance(values, list):
                sequence = IdentitySequence()
                sequence.extend(values)
                setattr(obj, name, sequence)
        for name in ('_actual_results', '_eval_records'):
            values = getattr(obj, name, None)
            if isinstance(values, list):
                setattr(obj, name, TailList(values, limit=limit))
        bound_metrics(obj, limit)


def bound_metrics(obj, limit):
    """Keep native cumulative totals while bounding optional sample lists."""
    for attribute in ('metrics', 'jev_metrics'):
        metrics = getattr(obj, attribute, None)
        if metrics is not None:
            for name in ('batch_sizes', 'batch_latencies', 'queue_wait_times', 'latencies'):
                values = getattr(metrics, name, None)
                if isinstance(values, list):
                    setattr(metrics, name, TailList(values, limit=limit))
