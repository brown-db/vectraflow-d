"""Paced text replay -> sem_window -> Jev sem_topk -> live posts and NDJSON.

Run with PYTHONPATH=src:. python -m tests.helpers.replay --help.
This is a finite, in-memory replay using the existing execution graph.
"""

import argparse
import asyncio
import csv
import hashlib
from contextlib import redirect_stdout
from contextlib import ExitStack
from itertools import islice
import json
import math
from pathlib import Path
import sys
import time

from vectraflow.core.execution_graph import ExecutionGraph
from vectraflow.pipeline.window_events import WindowEvents, WindowTopKEvents
from vectraflow.model.jev import create_jev_client
from vectraflow.op.op import Op
from vectraflow.op.source import SourceOp
from vectraflow.op.window.context import (
    JevTopKWindowFunction, StatelessWindowFunction, WindowContext,
)
from vectraflow.op.window.jev import (
    DEFAULT_CONTINUITY_INSTRUCTION, TumblingJevSemanticWindow,
)
from vectraflow.op.window.windowed_op import WindowedOp


DATA = Path(__file__).resolve().parents[2] / "examples/data/mide.tsv"
SCHEMA = {"input_id": "str", "index": "int", "text": "str"}
IMPORTANCE_QUESTION = (
    "Does this post contain a concrete factual claim or substantive new detail "
    "useful to a reader following this story? Answer no for insults, reactions, "
    "or repetition without new information."
)


def load_rows(path, offset, count):
    """Preserve file order and exclude every label from the operator input."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"text", "tweet_id"} <= set(reader.fieldnames or []):
            raise ValueError("TSV requires text and tweet_id columns")
        rows = [
            {"input_id": f"{index}:{row['tweet_id']}", "index": index, "text": row["text"]}
            for index, row in enumerate(islice(reader, offset, offset + count), offset)
        ]
    if not rows or any(not row["text"].strip() for row in rows):
        raise ValueError("slice must contain nonempty text rows")
    return rows


class LiveSink(Op):
    """Flush each event immediately; retain only input IDs for replay accounting."""

    def __init__(self, source, writer, readable_writer=None):
        super().__init__(enable_metrics=False)
        self.source = source
        self.writer = writer
        self.readable_writer = readable_writer
        self.seen_ids = []
        self.windows = 0
        self.before_eof = 0
        self.error = None
        self.selected_count = 0

    def get_output_schema(self):
        return {}

    def write(self, event):
        self.writer.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        self.writer.flush()

    async def process(self, tuples):
        try:
            for event in tuples:
                now = time.monotonic()
                arrivals = event.pop("_arrivals")
                event["arrival_to_emission_s"] = [now - stamp for stamp in arrivals]
                event["emitted_monotonic_s"] = now
                event["before_source_eof"] = not self.source.finished
                event["source_emitted_count"] = self.source.emitted_count
                self.write(event)
                self.selected_count += len(event.get("selected", []))
                if self.readable_writer is not None:
                    self.readable_writer.write(render_window(event))
                    self.readable_writer.flush()
                self.seen_ids.extend(event["input_ids"])
                self.windows += 1
                self.before_eof += int(event["before_source_eof"])
            # ExecutionGraph waits for terminal queue activity. Forward the
            # already-written events so an active long replay is not mistaken
            # for an idle sink and cancelled after DEFAULT_EXECUTION_TIMEOUT.
            return tuples
        except Exception as exc:
            self.error = exc
            raise


def render_window(event):
    lines = [f"\nWindow {event['window_id']} — {event['count']} posts; "
             f"closed by {event['reason']}; "
             f"{'live' if event['before_source_eof'] else 'source finished'}\n"]
    latencies = dict(zip(event["input_ids"], event["arrival_to_emission_s"]))
    for rank, item in enumerate(event.get("selected", []), 1):
        lines.append(f"  {rank}. P(yes)={item['probability']:.3f} | {item['input_id']} | "
                     f"arrival→output {latencies[item['input_id']]:.3f}s\n")
        # Indent every original line so posts remain readable as plain text.
        lines.extend(f"     {line}\n" for line in item["text"].splitlines())
    return "".join(lines)


async def verify_server(model, url, expected_run=None):
    """KEV echoes the requested alias: check its model card before inference too."""
    client = create_jev_client(model, url)
    try:
        response = await client._http_client.get(f"{url.rstrip('/')}/v1/models")
        response.raise_for_status()
        card = response.json()
        models = card.get("models", card.get("data", []))
        matches = [item for item in models if item.get("name", item.get("id")) == model]
        if len(matches) != 1:
            raise ValueError("configured model is absent or ambiguous in /v1/models")
        if expected_run and matches[0].get("run") != expected_run:
            raise ValueError("served checkpoint differs from --expected-run")
        if matches[0].get("truncate_states"):
            raise ValueError("server permits state truncation")
        return matches[0]
    finally:
        await client.close()


async def replay(rows, *, url, model, writer, arrival_rate=4.0, seed=42,
                 threshold=0.5, instructions=DEFAULT_CONTINUITY_INSTRUCTION,
                 max_window_size=None, timeout=120.0, topk=None,
                 importance_question=IMPORTANCE_QUESTION, readable_writer=None,
                 provenance=None):
    source = SourceOp(data=rows, schema=dict(SCHEMA), arrival_lambda=arrival_rate,
                      arrival_seed=seed, stamp_arrival=True)
    assigner = TumblingJevSemanticWindow(
        instructions=instructions, threshold=threshold, text_field="text",
        model_name=model, base_url=url, max_window_size=max_window_size,
    )
    assigner.decider.request_timeout_s = timeout
    function = (WindowEvents(max_window_size) if topk is None else WindowTopKEvents(
        k=topk, question=importance_question, model=model, url=url,
        timeout=timeout, max_window_size=max_window_size,
    ))
    window = WindowedOp(assigner, function)
    sink = LiveSink(source, writer, readable_writer)
    graph = ExecutionGraph()
    graph.add_node(source)
    graph.add_edge(source, window)
    graph.add_edge(window, sink)
    started = time.monotonic()
    try:
        if provenance is not None:
            sink.write({"type": "run", "schema_version": 2, **provenance})
        # Existing operators print diagnostics to stdout; reserve writer for NDJSON.
        with redirect_stdout(sys.stderr):
            await graph.execute()
        for op in (source, window, sink):
            if op.error is not None:
                raise RuntimeError(f"{type(op).__name__} failed") from op.error
        expected = [row["input_id"] for row in rows]
        if sink.seen_ids != expected or len(set(sink.seen_ids)) != len(expected):
            raise RuntimeError("input accounting failed: missing, duplicate or reordered input IDs")
        summary = {
            "type": "complete", "inputs": len(rows), "windows": sink.windows,
            "windows_before_source_eof": sink.before_eof,
            "decisions": assigner.decider.decisions, "decision_errors": assigner.decider.errors,
            "decision_request_time_s": assigner.decider.request_time_s,
            "replay_elapsed_s": time.monotonic() - started,
        }
        if topk is not None:
            op = function.selector.topk_op
            metrics = op.jev_metrics if op is not None else None
            summary.update(
                selected_posts=sink.selected_count,
                topk_requests=metrics.total_requests if metrics else 0,
                topk_errors=metrics.total_errors if metrics else 0,
                topk_request_time_s=metrics.total_latency if metrics else 0.0,
                topk_processing_time_s=function.processing_time_s,
                processing_time_s=window.metrics.total_processing_time,
            )
        sink.write(summary)
        if readable_writer is not None:
            readable_writer.write(f"\nComplete: {len(rows)} inputs, {sink.windows} windows, "
                                  f"{sink.selected_count} selected posts.\n")
            readable_writer.flush()
        return summary
    except Exception:
        op = function.selector.topk_op if topk is not None else None
        sink.write({"type": "error", "message": "replay failed; see stderr",
                    "emitted_inputs": len(sink.seen_ids),
                    "decision_errors": assigner.decider.errors,
                    "topk_requests": op.jev_metrics.total_requests if op is not None else 0,
                    "topk_errors": op.jev_metrics.total_errors if op is not None else 0})
        if readable_writer is not None:
            readable_writer.write("\nFAILED: incomplete replay; see error event and stderr.\n")
            readable_writer.flush()
        raise
    finally:
        await graph.cleanup()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="strict flat JSON config; CLI flags override it")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--offset", type=int, default=3600)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--arrival-rate", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jev-url")
    parser.add_argument("--jev-model", default="kev-latest")
    parser.add_argument("--expected-run", help="require this checkpoint in the model card")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--instruction", default=DEFAULT_CONTINUITY_INSTRUCTION)
    parser.add_argument("--max-window-size", type=int)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--output", type=Path, help="new NDJSON file; defaults to stdout")
    parser.add_argument("--readable-output", type=Path, help="new text report; defaults to stderr")
    parser.add_argument("--topk", type=int, default=3, help="posts selected per completed window")
    parser.add_argument("--importance-question", default=IMPORTANCE_QUESTION)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    config_path = pre.parse_known_args(argv)[0].config
    if config_path is not None:
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            actions = {action.dest: action for action in parser._actions
                       if action.dest not in {"help", "config"}}
            if not isinstance(config, dict) or set(config) - set(actions):
                raise ValueError("config must be an object with supported CLI option names (underscores)")
            for key, value in config.items():
                action = actions[key]
                if value is None and action.default is None:
                    continue
                kind = action.type or str
                if kind in (str, Path) and (not isinstance(value, str) or not value.strip()):
                    raise ValueError(f"{key} must be a nonempty string")
                if kind is int and type(value) is not int:
                    raise ValueError(f"{key} must be an integer")
                if kind is float and (type(value) not in (int, float)):
                    raise ValueError(f"{key} must be numeric")
                config[key] = kind(value)
            parser.set_defaults(**config)
        except (OSError, ValueError, TypeError) as exc:
            parser.error(f"invalid config: {exc}")
    args = parser.parse_args(argv)
    if not args.jev_url or not args.jev_url.strip():
        parser.error("jev-url is required, through config or CLI")
    if args.topk <= 0:
        parser.error("topk must be positive")
    if not args.importance_question.strip() or not args.instruction.strip():
        parser.error("instruction and importance-question must be nonempty")
    if args.output and args.readable_output and args.output.resolve() == args.readable_output.resolve():
        parser.error("output and readable-output must be different files")
    if args.offset < 0 or args.count <= 0:
        parser.error("offset must be nonnegative and count positive")
    if not math.isfinite(args.arrival_rate) or args.arrival_rate <= 0:
        parser.error("arrival-rate must be finite and positive")
    if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1:
        parser.error("threshold must be in [0, 1]")
    if args.max_window_size is not None and args.max_window_size <= 0:
        parser.error("max-window-size must be positive")
    if not math.isfinite(args.request_timeout) or args.request_timeout <= 0:
        parser.error("request-timeout must be finite and positive")
    return args


async def main(args):
    rows = load_rows(args.data, args.offset, args.count)
    card = await verify_server(args.jev_model, args.jev_url, args.expected_run)
    print(json.dumps({"served_model": card, "offset": args.offset, "count": len(rows),
                      "seed": args.seed, "threshold": args.threshold}), file=sys.stderr)
    options = dict(url=args.jev_url, model=args.jev_model, arrival_rate=args.arrival_rate,
                   seed=args.seed, threshold=args.threshold, instructions=args.instruction,
                   max_window_size=args.max_window_size, timeout=args.request_timeout,
                   topk=args.topk, importance_question=args.importance_question)
    resolved = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    provenance = {
        "pipeline": ["sem_window", "sem_topk"], "config": resolved,
        "served_model": card,
        "input_sha256": hashlib.sha256(json.dumps(
            rows, sort_keys=True, ensure_ascii=False
        ).encode("utf-8")).hexdigest(),
    }
    with ExitStack() as stack:
        writer = stack.enter_context(args.output.open("x", encoding="utf-8")) if args.output else sys.stdout
        readable = (stack.enter_context(args.readable_output.open("x", encoding="utf-8"))
                    if args.readable_output else sys.stderr)
        readable.write(f"Continuous query: sem_window → sem_topk({args.topk})\n"
                       f"Continuity: {args.instruction}\n"
                       f"Importance: {args.importance_question}\n"
                       f"Model: {args.jev_model}; checkpoint: {card.get('run', 'not reported')}\n")
        readable.flush()
        await replay(rows, writer=writer, readable_writer=readable,
                     provenance=provenance, **options)


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
