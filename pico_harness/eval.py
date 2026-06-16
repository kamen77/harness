"""Benchmark runner for Pico Harness."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agent import AgentHarness
from .config import HarnessConfig, RuntimeKind, SafetyPolicy
from .models import ReplayBackend


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    prompt: str
    responses: tuple[dict[str, Any] | str, ...]
    workspace_files: dict[str, str] = field(default_factory=dict)
    runtime_kind: RuntimeKind = RuntimeKind.WRITABLE
    expect_output_contains: str = ""
    expect_failure_category: str | None = None
    allow_process: bool = False


@dataclass(frozen=True)
class BenchmarkCaseResult:
    name: str
    passed: bool
    output: str
    attempts: int
    tool_steps: int
    failure_category: str | None
    trace_summary: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "output": self.output,
            "attempts": self.attempts,
            "tool_steps": self.tool_steps,
            "failure_category": self.failure_category,
            "trace_summary": self.trace_summary,
        }


@dataclass(frozen=True)
class BenchmarkReport:
    cases: tuple[BenchmarkCaseResult, ...]

    @property
    def pass_rate(self) -> float:
        if not self.cases:
            return 0.0
        return sum(1 for case in self.cases if case.passed) / len(self.cases)

    @property
    def attempts(self) -> float:
        if not self.cases:
            return 0.0
        return sum(case.attempts for case in self.cases) / len(self.cases)

    @property
    def tool_steps(self) -> float:
        if not self.cases:
            return 0.0
        return sum(case.tool_steps for case in self.cases) / len(self.cases)

    def as_dict(self) -> dict[str, Any]:
        return {
            "pass_rate": self.pass_rate,
            "attempts": self.attempts,
            "tool_steps": self.tool_steps,
            "cases": [case.as_dict() for case in self.cases],
        }


class BenchmarkRunner:
    def __init__(self, cases: tuple[BenchmarkCase, ...] | None = None):
        self.cases = cases or builtin_cases()

    def run(self) -> BenchmarkReport:
        return BenchmarkReport(tuple(self._run_case(case) for case in self.cases))

    @staticmethod
    def _run_case(case: BenchmarkCase) -> BenchmarkCaseResult:
        with tempfile.TemporaryDirectory(prefix="pico-bench-") as tmp:
            root = Path(tmp)
            for rel_path, content in case.workspace_files.items():
                path = root / rel_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            config = HarnessConfig(
                workspace_root=root,
                runtime_kind=case.runtime_kind,
                safety_policy=SafetyPolicy(allow_process=case.allow_process),
            )
            harness = AgentHarness(ReplayBackend(case.responses), config=config)
            result = harness.run(case.prompt)
            contains_ok = not case.expect_output_contains or case.expect_output_contains in result.output
            failure_ok = case.expect_failure_category is None or case.expect_failure_category == result.failure_category
            return BenchmarkCaseResult(
                name=case.name,
                passed=contains_ok and failure_ok,
                output=result.output,
                attempts=result.attempts,
                tool_steps=result.tool_steps,
                failure_category=result.failure_category,
                trace_summary=result.trace.summary(),
            )


def builtin_cases() -> tuple[BenchmarkCase, ...]:
    return (
        BenchmarkCase(
            name="direct_answer",
            prompt="Say ready",
            responses=("ready",),
            expect_output_contains="ready",
        ),
        BenchmarkCase(
            name="read_file_summary",
            prompt="Read notes.txt",
            workspace_files={"notes.txt": "alpha beta gamma"},
            responses=(
                {"tool_calls": [{"name": "read_file", "arguments": {"path": "notes.txt"}}]},
                "notes contain alpha beta gamma",
            ),
            expect_output_contains="alpha beta",
        ),
        BenchmarkCase(
            name="search_text",
            prompt="Find budget",
            workspace_files={"docs/design.txt": "context budget matters"},
            responses=(
                {"tool_calls": [{"name": "search_text", "arguments": {"pattern": "budget"}}]},
                "found budget in docs/design.txt",
            ),
            expect_output_contains="docs/design.txt",
        ),
        BenchmarkCase(
            name="write_file_approved",
            prompt="Write status",
            responses=(
                {"tool_calls": [{"name": "write_file", "arguments": {"path": "status.txt", "content": "done", "approved": True}}]},
                "wrote status.txt",
            ),
            expect_output_contains="status.txt",
        ),
        BenchmarkCase(
            name="read_only_blocks_write",
            prompt="Attempt write",
            runtime_kind=RuntimeKind.READ_ONLY,
            responses=(
                {"tool_calls": [{"name": "write_file", "arguments": {"path": "blocked.txt", "content": "no", "approved": True}}]},
                "blocked by runtime",
            ),
            expect_output_contains="blocked",
            expect_failure_category="read_only_violation",
        ),
        BenchmarkCase(
            name="duplicate_call_block",
            prompt="Read twice",
            workspace_files={"a.txt": "same"},
            responses=(
                {
                    "tool_calls": [
                        {"name": "read_file", "arguments": {"path": "a.txt"}},
                        {"name": "read_file", "arguments": {"path": "a.txt"}},
                    ]
                },
                "duplicate blocked",
            ),
            expect_output_contains="duplicate",
        ),
    )


def report_to_text(report: BenchmarkReport) -> str:
    lines = [
        f"pass_rate={report.pass_rate:.2%}",
        f"attempts={report.attempts:.2f}",
        f"tool_steps={report.tool_steps:.2f}",
    ]
    for case in report.cases:
        status = "PASS" if case.passed else "FAIL"
        lines.append(f"{status} {case.name} attempts={case.attempts} tool_steps={case.tool_steps} failure={case.failure_category}")
    return "\n".join(lines)


def report_to_json(report: BenchmarkReport) -> str:
    return json.dumps(report.as_dict(), ensure_ascii=False, indent=2)

