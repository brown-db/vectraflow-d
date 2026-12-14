"""Bounded WebSocket pull transport and Jetstream v2 create-only text adapter."""
import asyncio
from collections import Counter, OrderedDict
from datetime import datetime, timezone
import json
import re
from urllib.parse import urlencode, quote

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus

from .sources import SourceError


class WebSocketRecords:
    """One reader, bounded protocol buffers, and no independent producer queue.

    Subclasses supply the URL, normalization and an acknowledgement marker.
    A marker advances only when the consumer requests the next record, after
    TraceSource has accepted the yielded record into the graph queue.
    """
    max_message_bytes = 1024 * 1024
    subprotocol = 'xrpc.v1.json'

    def __init__(self, spec, status):
        self.spec, self.status = spec, status
        self.socket = None
        self.received = 0

    def request_url(self):
        raise NotImplementedError

    def normalize(self, message):
        raise NotImplementedError

    def acknowledge(self, marker):
        pass

    def details(self):
        return {}

    def emit(self, state, **data):
        self.status(state, {'transport': 'websocket', 'received': self.received, **self.details(), **data})

    async def __aiter__(self):
        failures = 0
        try:
            while True:
                self.emit('connecting')
                try:
                    async with connect(self.request_url(), subprotocols=[self.subprotocol], proxy=None,
                                       compression=None, open_timeout=10, close_timeout=2,
                                       max_size=self.max_message_bytes, max_queue=self.spec.buffer_frames) as socket:
                        self.socket = socket
                        if socket.subprotocol != self.subprotocol:
                            raise SourceError('jetstream_protocol_mismatch')
                        self.emit('connected')
                        async for message in socket:
                            row, marker = self.normalize(message)
                            failures = 0
                            if row is not None:
                                yield {**row, 'index': self.received}
                                self.received += 1
                            self.acknowledge(marker)
                            if self.spec.max_records is not None and self.received >= self.spec.max_records:
                                return
                    # Normal socket closure isn't EOF for a continuous source.
                except ConnectionClosed as exc:
                    if any(close is not None and close.code == 1009 for close in (exc.sent, exc.rcvd)):
                        raise SourceError('jetstream_message_too_large') from None
                except InvalidStatus as exc:
                    if exc.response.status_code not in {429, 500, 502, 503, 504}:
                        raise SourceError('jetstream_subscription_rejected') from None
                except (OSError, TimeoutError):
                    pass
                except InvalidHandshake:
                    raise SourceError('jetstream_handshake_failed') from None
                finally:
                    self.socket = None
                failures += 1
                delay = min(30.0, .5 * 2 ** min(failures - 1, 6))
                self.emit('reconnecting', code='jetstream_disconnected', retry_in_s=delay)
                await asyncio.sleep(delay)
        finally:
            await self.aclose()
            self.emit('disconnected')

    async def aclose(self):
        if self.socket is not None:
            await self.socket.close()
            self.socket = None


class JetstreamRecords(WebSocketRecords):
    """Emit new posts only; stream mutations never imply ranking retractions."""
    collection = 'app.bsky.feed.post'

    def __init__(self, spec, status):
        super().__init__(spec, status)
        self.cursor = spec.cursor
        self.seen = OrderedDict()
        self.ignored = Counter()

    def details(self):
        return {'cursor': self.cursor, 'ignored': dict(self.ignored)}

    def request_url(self):
        params = [('collections', self.collection), ('kinds', 'commit')]
        params.extend(('dids', did) for did in self.spec.wanted_dids)
        if self.cursor is not None:
            params.append(('cursor', str(self.cursor)))
        return self.spec.url + '?' + urlencode(params)

    def acknowledge(self, marker):
        if marker is not None:
            self.cursor = marker if self.cursor is None else max(self.cursor, marker)

    def skip(self, reason, marker):
        self.ignored[reason] += 1
        if self.ignored[reason] == 1 or self.ignored[reason] % 100 == 0:
            self.emit('record_ignored', reason=reason)
        return None, marker

    @staticmethod
    def timestamp(value):
        if not isinstance(value, str):
            raise SourceError('jetstream_invalid_timestamp')
        try:
            stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
            if stamp.tzinfo is None:
                raise ValueError()
            return stamp.astimezone(timezone.utc).isoformat()
        except (ValueError, OverflowError):
            raise SourceError('jetstream_invalid_timestamp') from None

    def normalize(self, message):
        if not isinstance(message, str):
            raise SourceError('jetstream_binary_unsupported')
        try:
            envelope = json.loads(message)
        except (ValueError, TypeError):
            raise SourceError('jetstream_invalid_json') from None
        if not isinstance(envelope, dict):
            raise SourceError('jetstream_invalid_envelope')
        if envelope.get('$type') == 'error':
            code = ('jetstream_consumer_too_slow' if envelope.get('error') == 'ConsumerTooSlow' else 'jetstream_server_error')
            raise SourceError(code)
        event = envelope.get('payload')
        if envelope.get('$type') != 'message' or not isinstance(event, dict):
            raise SourceError('jetstream_invalid_envelope')
        event_type = event.get('$type')
        if not isinstance(event_type, str) or not event_type.startswith('network.bsky.jetstream.subscribeEvents#'):
            raise SourceError('jetstream_invalid_envelope')
        kind = event_type.rsplit('#', 1)[-1]
        if kind == 'info':
            if event.get('name') in {'OutdatedCursor', 'FutureCursor'}:
                raise SourceError('jetstream_cursor_unavailable')
            raise SourceError('jetstream_info_unsupported')
        seq = event.get('seq')
        if type(seq) is not int or not 0 <= seq < 10**15:
            raise SourceError('jetstream_invalid_sequence')
        if self.cursor is not None and seq <= self.cursor:
            return self.skip('replayed_event', None)
        if kind in {'identity', 'account', 'sync'}:
            return self.skip(kind, seq)
        if kind != 'commit':
            raise SourceError('jetstream_event_unsupported')
        if event.get('collection') != self.collection:
            return self.skip('other_collection', seq)
        operation = event.get('operation')
        if operation in {'update', 'delete'}:
            return self.skip(operation, seq)
        if operation != 'create':
            raise SourceError('jetstream_operation_unsupported')
        did, rkey, record = event.get('did'), event.get('rkey'), event.get('record')
        if (not isinstance(did, str) or not re.fullmatch(r'did:[a-z]+:[A-Za-z0-9._:%-]+', did)
                or not isinstance(rkey, str) or not re.fullmatch(r'[A-Za-z0-9._~:-]{1,512}', rkey)
                or rkey in {'.', '..'} or not isinstance(record, dict) or record.get('$type') != self.collection):
            raise SourceError('jetstream_invalid_post')
        if self.spec.wanted_dids and did not in self.spec.wanted_dids:
            return self.skip('other_account', seq)
        text = record.get('text')
        if not isinstance(text, str) or len(text) > 20000:
            raise SourceError('jetstream_invalid_post_text')
        if not text.strip():
            return self.skip('empty_text', seq)
        uri = f'at://{did}/{self.collection}/{rkey}'
        if uri in self.seen:
            self.seen.move_to_end(uri)
            return self.skip('duplicate_post', seq)
        cid, rev = event.get('cid'), event.get('rev')
        if not isinstance(cid, str) or not 1 <= len(cid) <= 512 or not isinstance(rev, str) or not 1 <= len(rev) <= 512:
            raise SourceError('jetstream_invalid_post')
        event_time = self.timestamp(event.get('time'))
        published = self.timestamp(record.get('createdAt', event.get('time')))
        self.seen[uri] = None
        if len(self.seen) > self.spec.dedup_capacity:
            self.seen.popitem(last=False)
        row = {'id': uri, 'input_id': uri, 'text': text, 'published_at': published,
                'provenance': {'source_type': 'jetstream', 'source_url': self.spec.url,
                               'original_id': uri, 'uri': uri, 'did': did, 'rkey': rkey,
                               'event_seq': seq, 'event_time': event_time,
                               'original_timestamp': record.get('createdAt', ''),
                               'cid': cid, 'commit_revision': rev,
                               'url': f'https://bsky.app/profile/{quote(did, safe=":")}/post/{quote(rkey, safe="")}'}}
        return row, seq
