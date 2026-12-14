export const VERSION = 'watchlist.v1';
export const TERMINAL = new Set(['completed', 'failed', 'cancelled']);
export const clone = value => structuredClone(value);

export function initialSnapshot(config, total, runId, mode = 'recorded') {
  return {
    schema_version: VERSION, run_id: runId, mode, status: 'created', seq: 0,
    config: clone(config), total_articles: total, provenance: null, articles: {},
    semantics: { retention: 'best matching since run start; no expiry', reset: 'fresh operator for each run', score: 'model answer score, not calibrated confidence' },
    watchlists: Object.fromEntries(config.questions.map(q => [q.id, { revision: 0, items: [] }])),
    counts: { arrivals: 0, decisions: 0, inference_errors: 0, ranking_updates: 0 }, terminal: null,
  };
}

// This is a protocol reducer, not a ranker. Item order/scores come from events.
export class EventStore {
  constructor(snapshot) {
    this.snapshot = clone(snapshot);
    this.events = [];
    this.decisions = {};
    this.changes = [];
  }

  accept(event) {
    const s = this.snapshot;
    if (event.schema_version !== VERSION || event.run_id !== s.run_id || event.mode !== s.mode) {
      throw new Error('The event stream does not match this run or schema version.');
    }
    if (!Number.isInteger(event.seq) || event.seq < 1) throw new Error('Invalid event sequence.');
    if (event.seq <= s.seq) {
      // Initial POST snapshot already includes run_created; retain the genuine
      // event for export without applying it twice. Reconnect duplicates are ignored.
      if (event.seq === 1 && s.seq === 1 && !this.events.length && event.type === 'run_created') {
        this.events.push(clone(event));
        return true;
      }
      return false;
    }
    if (event.seq !== s.seq + 1) throw new Error('An event is missing. Reconnect from the last sequence.');
    const d = event.data;
    switch (event.type) {
      case 'run_created': break;
      case 'run_started': s.status = 'running'; s.provenance = clone(d.provenance); break;
      case 'article':
        if (s.articles[d.article.id]) throw new Error('Duplicate article arrival.');
        s.articles[d.article.id] = clone(d.article);
        s.counts.arrivals += 1;
        break;
      case 'decision':
        if (!s.articles[d.article_id] || !s.watchlists[d.query_id]) throw new Error('Unknown decision IDs.');
        (this.decisions[d.article_id] ??= {})[d.query_id] = clone(d);
        s.counts.decisions += 1;
        s.counts.inference_errors += Number(d.outcome === 'error');
        break;
      case 'ranking_update': {
        const previous = s.watchlists[d.query_id];
        if (!previous || d.revision !== previous.revision + 1) throw new Error('Invalid watchlist revision.');
        if (d.items.length > s.config.k || new Set(d.items.map(x => x.article_id)).size !== d.items.length ||
            d.items.some((x, i) => x.rank !== i + 1 || !s.articles[x.article_id] || !Number.isFinite(x.score))) {
          throw new Error('Invalid captured ranking.');
        }
        const old = new Map(previous.items.map(x => [x.article_id, x]));
        const current = new Map(d.items.map(x => [x.article_id, x]));
        const entries = [];
        for (const item of d.items) {
          const before = old.get(item.article_id);
          if (!before) entries.push({ type: 'entered', ...item });
          else if (before.rank !== item.rank) entries.push({ type: 'moved', from: before.rank, ...item });
        }
        for (const item of previous.items) if (!current.has(item.article_id)) entries.push({ type: 'left', ...item });
        this.changes.push({ seq: event.seq, queryId: d.query_id, revision: d.revision,
          at: d.captured_elapsed_s ?? event.elapsed_s, entries, beforeSourceEOF: d.before_source_eof });
        s.watchlists[d.query_id] = { revision: d.revision, items: clone(d.items) };
        s.counts.ranking_updates += 1;
        break;
      }
      case 'completed': case 'failed': case 'cancelled':
        s.status = event.type; s.terminal = clone(d); break;
      default: throw new Error(`Unsupported ${VERSION} event: ${event.type}`);
    }
    s.seq = event.seq;
    this.events.push(clone(event));
    return true;
  }

  decision(articleId, queryId) { return this.decisions[articleId]?.[queryId]; }
}
