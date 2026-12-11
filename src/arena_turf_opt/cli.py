"""Command-line interface for demo, bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .http_api import create_http_server
from .pipeline import ArenaTurfPipeline


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for arena_turf_opt CLI subcommands."""
    parser = argparse.ArgumentParser(
        prog="arena_turf_opt",
        description="Equestrian arena sea-sand and polyester-felt footing mix ranking CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser(
        "demo", help="Run end-to-end demo and five-state equivalence verification"
    )
    demo_parser.add_argument("--db", default=":memory:", help="SQLite database path")

    bench_parser = subparsers.add_parser(
        "bench", help="Run O(N) throughput, P95 latency, and tracemalloc memory benchmark"
    )
    bench_parser.add_argument("--paddocks", type=int, default=600, help="Number of paddock records")
    bench_parser.add_argument("--batch-size", type=int, default=16, help="Micro-batch size")

    subparsers.add_parser(
        "fault-replay", help="Replay numerical, safety, epoch, lock, and retraction faults"
    )

    serve_parser = subparsers.add_parser("serve", help="Start the standard-library HTTP server")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    serve_parser.add_argument("--port", type=int, default=8080, help="Bind port")
    serve_parser.add_argument(
        "--db",
        default=os.environ.get("ARENA_TURF_DB", ":memory:"),
        help="SQLite database file path",
    )
    return parser


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        pipe = ArenaTurfPipeline(db_path=args.db)
        try:
            result = pipe.run_demo()
            _print_json(result)
            return 0 if result["five_state_equivalence"]["passed"] else 1
        finally:
            pipe.close()

    if args.command == "bench":
        pipe = ArenaTurfPipeline(db_path=":memory:")
        try:
            result = pipe.run_benchmark(paddocks=args.paddocks, batch_size=args.batch_size)
            _print_json(result)
            return 0
        finally:
            pipe.close()

    if args.command == "fault-replay":
        pipe = ArenaTurfPipeline(db_path=":memory:")
        try:
            result = pipe.run_fault_replay()
            _print_json(result)
            return 0 if result["all_passed"] else 1
        finally:
            pipe.close()

    if args.command == "serve":
        server = create_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            host, port = server.server_address[:2]
            print(
                json.dumps(
                    {"status": "listening", "host": host, "port": port, "db": args.db},
                    ensure_ascii=False,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            server.pipeline.close()
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
