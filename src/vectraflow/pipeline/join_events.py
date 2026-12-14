"""Finite two-source observations and projection over maintained embedding join."""

import asyncio
from collections import deque
import time

import httpx

from vectraflow.model.embeddings import Embedding, EmbeddingType, VLLMEmbedding
from vectraflow.op.source import SourceOp
from vectraflow.op.join import BatchJoinOp
from vectraflow.op.embeddings_op.embedding_join import EmbeddingBatchJoinImpl
from vectraflow.watchlist.engine import RunFailure
from .spec import ARTICLE_FIELDS

SIDE_FIELDS = {**ARTICLE_FIELDS, 'original_id': 'str', 'source_id': 'str'}


def scoped_rows(rows, source):
    return [{**row, 'id': f"{source.id}:{row['id']}", 'input_id': f"{source.id}:{row['input_id']}",
             'original_id': row['id'], 'source_id': source.id} for row in rows]


def side_schema(side):
    return {**{f'{side}_{k}': v for k, v in SIDE_FIELDS.items()}, f'_{side}_arrival_monotonic_s': 'float'}


def pair_lineage(left, right):
    return {'input_ids': [*left, *right], 'left_input_ids': list(left), 'right_input_ids': list(right)}


class JoinEmbeddingClient(VLLMEmbedding):
    """Maintained HTTP embedding transport with strict identity and no input truncation."""

    def __init__(self, model, url, timeout, *, http_client=None):
        self._http_client = http_client if http_client is not None else httpx.AsyncClient(timeout=timeout)
        super().__init__(model, url, http_client=self._http_client, request_timeout_s=timeout,
                         truncate_inputs=False, strict_output=True)

    async def provenance(self, profile):
        try:
            response = await self._http_client.get(f'{self.client.base_url}models')
            response.raise_for_status()
            matches = [m for m in response.json()['data'] if m['id'] == profile.model]
            if len(matches) != 1 or profile.checkpoint and matches[0].get('checkpoint') != profile.checkpoint:
                raise ValueError('embedding identity mismatch')
            return {'backend': 'embedding', 'mode': 'live', 'model': profile.model,
                    'checkpoint': matches[0].get('checkpoint'), 'checkpoint_verified': bool(profile.checkpoint),
                    'synthetic': False, 'input_truncation': False}
        except Exception:
            raise RunFailure('embedding_identity_failed') from None


class JoinReplaySource(SourceOp):
    def __init__(self, spec, rows, side, trace):
        self.spec, self.side, self.trace = spec, side, trace
        self.public_rows = scoped_rows(rows, spec)
        data = [{f'{side}_{k}': row[k] for k in SIDE_FIELDS} for row in self.public_rows]
        super().__init__(data=data, schema={f'{side}_{k}': v for k, v in SIDE_FIELDS.items()},
                         arrival_lambda=spec.arrival_rate, arrival_seed=spec.seed)
        self.set_instance_name(spec.id)

    def get_output_schema(self):
        return side_schema(self.side)

    async def _emit_record(self, row):
        row[f'_{self.side}_arrival_monotonic_s'] = time.monotonic()
        await super()._emit_record(row)
        public = {k: row[f'{self.side}_{k}'] for k in SIDE_FIELDS}
        self.trace.emit('article', {'article': public, 'side': self.side, 'source_id': self.spec.id,
            'arrival_elapsed_s': row[f'_{self.side}_arrival_monotonic_s'] - self.trace.started}, self.spec.id,
            lineage={'input_ids': [public['input_id']], 'source_id': self.spec.id, 'side': self.side})


class ObservedEmbedding(Embedding):
    """Borrow the run-owned client and report request/input lineage, without encoding."""

    def __init__(self, client, trace, step_id):
        self.client, self.trace, self.step_id = client, trace, step_id
        self.contexts = deque()

    def prepare(self, left, right, batch_size):
        self.contexts.clear()
        for side, rows in [('left', left), ('right', right)]:
            for start in range(0, len(rows), batch_size):
                self.contexts.append((side, rows[start:start + batch_size]))

    async def get_embeddings(self, texts):
        side, rows = self.contexts.popleft()
        ids = [r[f'{side}_input_id'] for r in rows]
        lineage = pair_lineage(ids if side == 'left' else [], ids if side == 'right' else [])
        started = time.monotonic()
        try:
            vectors = await self.client.get_embeddings(texts)
            self.trace.emit('embedding_batch', {'outcome': 'received', 'side': side, 'input_ids': ids,
                'processing_s': time.monotonic() - started,
                'arrival_to_emission_s': [time.monotonic() - r[f'_{side}_arrival_monotonic_s'] for r in rows]},
                self.step_id, lineage=lineage)
            return vectors
        except BaseException as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            self.trace.emit('embedding_batch', {'outcome': 'cancelled' if cancelled else 'error',
                'input_ids': ids, 'side': side, 'error_code': 'cancelled' if cancelled else 'embedding_failed',
                'processing_s': time.monotonic() - started}, self.step_id, lineage=lineage)
            if cancelled:
                raise
            raise RunFailure('embedding_failed') from None


class TracedEmbeddingJoin(EmbeddingBatchJoinImpl):
    def __init__(self, step, client, trace):
        self.step, self.trace = step, trace
        self.observer = ObservedEmbedding(client, trace, step.id)
        super().__init__(left_join_keys=[f'left_{k}' for k in step.params.left_on],
            right_join_keys=[f'right_{k}' for k in step.params.right_on],
            output_schema={**side_schema('left'), **side_schema('right'), 'similarity': 'float'},
            embedding_type=EmbeddingType.VLLM, embedding_client=self.observer, strict_embeddings=True,
            similarity_threshold=step.params.similarity_threshold, top_k_per_left=step.params.top_k_per_left,
            similarity_field='similarity', include_field_names=False, embedding_batch_size=32)
        self.seen_left, self.seen_right = [], []
        self.cancel_observed = False

    async def finalize(self, left_table, right_table):
        left = left_table.get_dataframe().to_dict('records')
        right = right_table.get_dataframe().to_dict('records')
        self.seen_left = [r['left_input_id'] for r in left]
        self.seen_right = [r['right_input_id'] for r in right]
        lineage = pair_lineage(self.seen_left, self.seen_right)
        self.observer.prepare(left, right, self.embedding_batch_size)
        self.trace.emit('operator_input', {'input_ids': lineage['input_ids'], 'value': {
            'left': [{k: row[f'left_{k}'] for k in self.step.params.left_on} for row in left],
            'right': [{k: row[f'right_{k}'] for k in self.step.params.right_on} for row in right]}},
            self.step.id, lineage=lineage)
        started = time.monotonic()
        try:
            result = await super().finalize(left_table, right_table)
            self.trace.emit('join_result', {'outcome': 'matched', 'input_ids': lineage['input_ids'],
                'left_count': len(left), 'right_count': len(right), 'pair_count': len(result),
                'processing_s': time.monotonic() - started,
                'arrival_to_emission_s': [time.monotonic() - r[f'_{side}_arrival_monotonic_s']
                                          for side, rows in [('left', left), ('right', right)] for r in rows],
                'after_both_source_eof': True}, self.step.id, lineage=lineage)
            return result
        except BaseException as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            self.cancel_observed = cancelled
            self.trace.emit('join_result', {'outcome': 'cancelled' if cancelled else 'error',
                'input_ids': lineage['input_ids'], 'error_code': 'cancelled' if cancelled else 'join_failed',
                'processing_s': time.monotonic() - started}, self.step.id, lineage=lineage)
            if cancelled:
                raise
            raise RunFailure('join_failed') from None


class TracedBatchJoin(BatchJoinOp):
    def __init__(self, step, client, trace):
        self.step, self.trace = step, trace
        super().__init__(side_schema('left'), side_schema('right'), TracedEmbeddingJoin(step, client, trace),
                         enable_metrics=False, instance_name=step.id)

    async def run(self):
        try:
            await super().run()
        except asyncio.CancelledError:
            if not self.join_impl.cancel_observed:
                self.trace.emit('join_result', {'outcome': 'cancelled', 'input_ids': [], 'error_code': 'cancelled'}, self.step.id)
            raise

    async def cleanup(self):
        self.left_table.df = self.left_table.df.iloc[0:0].copy()
        self.right_table.df = self.right_table.df.iloc[0:0].copy()
        self.join_impl._similarity_matrix = None
        self.join_impl.observer.contexts.clear()


def public_pair(row):
    left = {k: row[f'left_{k}'] for k in SIDE_FIELDS}
    right = {k: row[f'right_{k}'] for k in SIDE_FIELDS}
    return {'left': left, 'right': right, 'similarity': row['similarity'],
            **pair_lineage([left['input_id']], [right['input_id']]),
            'arrival_to_emission_s': [time.monotonic() - row[f'_{side}_arrival_monotonic_s'] for side in ['left', 'right']]}
