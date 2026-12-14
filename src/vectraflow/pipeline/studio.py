"""Start the local workbench, bound to loopback by default."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--check", metavar="PIPELINE_JSON",
                        help="Validate a configuration and check runtime/model metadata, then exit without ingesting or scoring")
    args = parser.parse_args()
    if args.check:
        import asyncio
        import json
        from .doctor import check_configuration
        result = asyncio.run(check_configuration(args.check))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["ok"] else 1)
    import uvicorn
    uvicorn.run("vectraflow.pipeline.api:create_app", factory=True, host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
