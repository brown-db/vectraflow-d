"""Pull-based ingestion: one record per await, with downstream backpressure.

Adapters own transport and normalization; the graph source owns arrival timing
and publication. No operator or model logic lives here.
"""
import asyncio
from collections import OrderedDict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
from html import unescape
import random
import re
from typing import AsyncIterator, Protocol
from urllib.parse import urlsplit, urlunsplit
import xml.etree.ElementTree as ET

import httpx


class RecordSource(Protocol):
    def __aiter__(self) -> AsyncIterator[dict]: ...
    async def aclose(self) -> None: ...


class ReplayRecords:
    def __init__(self, spec, rows):
        self.spec, self.rows = spec, rows

    async def __aiter__(self):
        rng = random.Random(self.spec.seed)
        for index, row in enumerate(self.rows):
            if index:
                await asyncio.sleep(rng.expovariate(self.spec.arrival_rate))
            yield dict(row)

    async def aclose(self):
        pass


def public_link(value):
    """Never publish URL credentials or opaque query tokens from a feed."""
    try:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            return ""
        host = parts.hostname
        if ":" in host:
            host = f"[{host}]"
        return urlunsplit((parts.scheme, host + (f":{parts.port}" if parts.port else ""), parts.path, "", ""))
    except ValueError:
        return ""


class FeedTreeBuilder(ET.TreeBuilder):
    def doctype(self, name, pubid, system):
        # Parser-level rejection also covers UTF-16/32 encoded declarations.
        raise ValueError("unsupported XML declarations")


def parse_feed(content, feed_url):
    if b"<!DOCTYPE" in content.upper() or b"<!ENTITY" in content.upper():
        raise ValueError("unsupported XML declarations")
    root = ET.fromstring(content, parser=ET.XMLParser(target=FeedTreeBuilder()))
    local = lambda tag: tag.rsplit("}", 1)[-1]
    if local(root.tag) not in {"rss", "feed", "RDF"}:
        raise ValueError("not an RSS/Atom feed")
    records = []
    for item in root.iter():
        if local(item.tag) not in {"item", "entry"}:
            continue
        fields = {}
        link = ""
        for child in item:
            name = local(child.tag)
            value = "".join(child.itertext()).strip()
            fields.setdefault(name, value)
            if name == "link" and (child.get("rel", "alternate") == "alternate"):
                link = child.get("href", value)
        clean = lambda text: unescape(re.sub(r"<[^>]*>", " ", text)).strip()
        text = "\n".join(filter(None, [clean(fields.get("title", "")), clean(fields.get("description") or fields.get("summary") or fields.get("content") or "")]))
        if not text:
            continue
        raw_date = fields.get("published") or fields.get("pubDate") or fields.get("updated") or fields.get("date") or ""
        published = raw_date
        if raw_date:
            try:
                try:
                    stamp = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
                except ValueError:
                    stamp = parsedate_to_datetime(raw_date)
                published = stamp.replace(tzinfo=stamp.tzinfo or timezone.utc).astimezone(timezone.utc).isoformat()
            except (ValueError, TypeError, OverflowError):
                pass  # preserve unparseable upstream timestamps verbatim
        original = fields.get("guid") or fields.get("id") or link or hashlib.sha256((text + raw_date).encode()).hexdigest()
        identity = hashlib.sha256((feed_url + "\0" + original).encode()).hexdigest()
        records.append({"id": f"rss:{identity}", "input_id": f"rss:{identity}", "text": text[:20000],
                        "published_at": published,
                        "provenance": {"source_type": "rss", "feed_url": feed_url,
                                       "original_id": public_link(original) if original.lower().startswith(("http:", "https:")) else original,
                                       "url": public_link(link), "original_timestamp": raw_date}})
    return records


class HTTPPollingRecords:
    """Reusable periodic HTTP pull loop; subclasses normalize bounded responses.

    No producer task or unbounded pending queue. Slow consumers delay the next
    poll. A bounded LRU deduplicates identities for this run, not forever.
    """
    max_response_bytes = 2 * 1024 * 1024

    def __init__(self, spec, status, *, client=None):
        self.spec, self.status = spec, status
        self.client = client or httpx.AsyncClient(timeout=10.0, follow_redirects=False, trust_env=False)
        self.seen = OrderedDict()
        self.previous_snapshot = set()
        self.initialized = False
        self.statistics = dict(poll_attempts=0, poll_successes=0, poll_failures=0,
                               received_records=0, within_response_duplicates=0,
                               dedup_suppressed=0, skipped_history=0)

    def report(self, state, data=None):
        # Copy fixed-size totals into each status; no per-poll history is retained.
        self.status(state, {**(data or {}), "statistics": dict(self.statistics)})

    def normalize(self, body):
        raise NotImplementedError

    def remember(self, identity):
        self.seen[identity] = None
        self.seen.move_to_end(identity)
        if len(self.seen) > self.spec.dedup_capacity:
            self.seen.popitem(last=False)

    def initial_records(self, rows, *, now=None):
        """Select recent initial history; preserve feed order among selected rows."""
        now = now or datetime.now(timezone.utc)
        dated = []
        for index, row in enumerate(rows):
            try:
                stamp = datetime.fromisoformat(row["published_at"].replace("Z", "+00:00"))
                stamp = stamp.replace(tzinfo=stamp.tzinfo or timezone.utc)
                age = (now - stamp).total_seconds() / 3600
            except (ValueError, TypeError):
                stamp, age = None, None
            if self.spec.initial_max_age_hours is not None and (age is None or age > self.spec.initial_max_age_hours):
                continue
            dated.append((index, stamp.timestamp() if stamp is not None else float("-inf")))
        newest = sorted(dated, key=lambda item: -item[1])[:self.spec.initial_max_records]
        selected = {index for index, _ in newest}
        return [row for index, row in enumerate(rows) if index in selected]

    async def __aiter__(self):
        index, failures = 0, 0
        try:
            while True:
                self.statistics["poll_attempts"] += 1
                self.report("poll_started")
                try:
                    async with self.client.stream("GET", self.spec.url, headers={"Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml"}) as response:
                        response.raise_for_status()
                        body = bytearray()
                        async for chunk in response.aiter_bytes():
                            body.extend(chunk)
                            if len(body) > self.max_response_bytes:
                                raise ValueError("feed too large")
                    rows = self.normalize(bytes(body))
                    raw_received = len(rows)
                    # Collapse duplicate identities in one response. The previous
                    # snapshot is response-bounded and also remembers history we
                    # intentionally skipped, so it cannot leak in on the next poll.
                    rows = list({row["input_id"]: row for row in rows}.values())
                    snapshot_ids = {row["input_id"] for row in rows}
                    received = len(rows)
                    self.statistics["poll_successes"] += 1
                    self.statistics["received_records"] += raw_received
                    self.statistics["within_response_duplicates"] += raw_received - received
                    if not self.initialized:
                        initial = self.initial_records(rows)
                        selected_ids = {row["input_id"] for row in initial}
                        for row in rows:
                            if row["input_id"] not in selected_ids:
                                self.remember(row["input_id"])
                        rows = initial
                        self.initialized = True
                        self.statistics["skipped_history"] += received - len(rows)
                        self.report("initial_snapshot", {"available": received, "selected": len(rows),
                                    "skipped_history": received - len(rows)})
                    self.statistics["dedup_suppressed"] += sum(row["input_id"] in self.previous_snapshot for row in rows)
                    rows = [row for row in rows if row["input_id"] not in self.previous_snapshot]
                    failures = 0
                    self.report("poll_succeeded", {"received": received, "new_records": sum(row["input_id"] not in self.seen for row in rows)})
                    for row in rows:
                        identity = row["input_id"]
                        if identity in self.seen:
                            self.statistics["dedup_suppressed"] += 1
                            self.seen.move_to_end(identity)
                            continue
                        self.remember(identity)
                        yield {**row, "index": index}
                        index += 1
                        if self.spec.max_records is not None and index >= self.spec.max_records:
                            return
                    self.previous_snapshot = snapshot_ids
                except (httpx.HTTPError, ValueError, ET.ParseError):
                    failures += 1
                    self.statistics["poll_failures"] += 1
                    self.report("retrying", {"code": "feed_poll_failed", "consecutive_failures": failures})
                delay = min(max(300.0, self.spec.poll_interval_s), self.spec.poll_interval_s * 2 ** min(failures, 8))
                self.report("waiting_for_poll", {"retry_in_s": delay})
                await asyncio.sleep(delay)
        finally:
            await self.aclose()

    async def aclose(self):
        await self.client.aclose()


class RSSRecords(HTTPPollingRecords):
    def normalize(self, body):
        return parse_feed(body, self.spec.url)


class SourceError(Exception):
    """Static public source failure code, never a transport exception or URL."""
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def record_source(spec, rows, status):
    """Transport selection is independent of the semantic operator chain."""
    if spec.type == "replay":
        return ReplayRecords(spec, rows)
    if spec.type == "rss":
        return RSSRecords(spec, status)
    if spec.type == "jetstream":
        from .jetstream import JetstreamRecords
        return JetstreamRecords(spec, status)
    raise ValueError("unsupported record source")
