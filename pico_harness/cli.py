"""Command-line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import AgentHarness
from .config import HarnessConfig, RuntimeKind
from .eval import BenchmarkRunner, report_to_json, report_to_text
from .memory import MemoryStore
from .models import create_backend


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pico-harness")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="Run a single prompt")
    run_parser.add_argument("--prompt", required=True)
    run_parser.add_argument("--backend", default="echo", choices=["echo", "openai", "anthropic"])
    run_parser.add_argument("--model")
    run_parser.add_argument("--workspace", default=".")
    run_parser.add_argument("--runtime", default="writable", choices=[kind.value for kind in RuntimeKind])
    run_parser.add_argument("--memory", default=".pico/memory.jsonl")
    run_parser.add_argument("--json", action="store_true")

    bench_parser = sub.add_parser("bench", help="Run built-in benchmark")
    bench_parser.add_argument("--json", action="store_true")

    memory_parser = sub.add_parser("memory", help="Manage structured memory")
    memory_sub = memory_parser.add_subparsers(dest="memory_command", required=True)
    add_parser = memory_sub.add_parser("add", help="Add memory")
    add_parser.add_argument("text")
    add_parser.add_argument("--scope", default="session", choices=["task", "file", "session"])
    add_parser.add_argument("--tag", action="append", default=[])
    add_parser.add_argument("--memory", default=".pico/memory.jsonl")
    recall_parser = memory_sub.add_parser("recall", help="Recall memory")
    recall_parser.add_argument("query")
    recall_parser.add_argument("--limit", type=int, default=5)
    recall_parser.add_argument("--memory", default=".pico/memory.jsonl")

    args = parser.parse_args(argv)
    if args.command == "run":
        config = HarnessConfig(workspace_root=Path(args.workspace), runtime_kind=RuntimeKind(args.runtime))
        memory = MemoryStore(Path(args.memory))
        harness = AgentHarness(create_backend(args.backend, args.model), config=config, memory=memory)
        result = harness.run(args.prompt)
        if args.json:
            print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
        else:
            print(result.output)
        return 0 if result.success else 1
    if args.command == "bench":
        report = BenchmarkRunner().run()
        print(report_to_json(report) if args.json else report_to_text(report))
        return 0 if report.pass_rate == 1.0 else 1
    if args.command == "memory":
        memory = MemoryStore(Path(args.memory))
        if args.memory_command == "add":
            record = memory.add(args.text, scope=args.scope, tags=args.tag)
            print(record.id)
            return 0
        if args.memory_command == "recall":
            for record in memory.recall(args.query, limit=args.limit):
                tags = ",".join(record.tags)
                print(f"{record.id}\t{record.scope}\t{tags}\t{record.text}")
            return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

