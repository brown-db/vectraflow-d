"""Local JSON authoring -> validated plan -> real graph -> flushed NDJSON."""

import argparse
import asyncio
from contextlib import ExitStack
import json
from pathlib import Path
import sys

from .spec import PipelineSpec, executable_plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["schema", "validate", "run", "convert-v1"])
    parser.add_argument("spec", nargs="?", type=Path)
    parser.add_argument("--events", type=Path, help="Flushed NDJSON output (default stdout)")
    args = parser.parse_args(argv)
    if args.command == "schema":
        print(json.dumps(PipelineSpec.model_json_schema(), indent=2))
        return 0
    if not args.spec:
        parser.error("spec JSON path is required")
    if args.command == "convert-v1":
        from .migrate import convert_v1
        try:
            converted = convert_v1(json.loads(args.spec.read_text()))
        except (ValueError, OSError) as exc:
            print(f"Conversion failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(converted, indent=2, ensure_ascii=False))
        return 0
    try:
        spec = PipelineSpec.model_validate_json(args.spec.read_text())
        plan = executable_plan(spec)
    except (ValueError, OSError) as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 2
    if args.command == "validate":
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    async def execute(writer):
        from .runtime import materialize

        def emit(event):
            writer.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            writer.flush()

        run = await materialize(spec, on_event=emit)
        result = await run.execute()
        return 0 if result["status"] == "completed" else 1

    try:
        with ExitStack() as stack:
            writer = stack.enter_context(args.events.open("w", encoding="utf-8")) if args.events else sys.stdout
            return asyncio.run(execute(writer))
    except KeyboardInterrupt:
        return 130
    except Exception:
        # Provider exceptions can contain private endpoint/credential details.
        print("Materialization failed; check source bounds and server-side backend configuration.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
