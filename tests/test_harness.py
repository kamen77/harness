from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from http import HTTPStatus
from pathlib import Path
from unittest.mock import patch

from pico_harness.agent import AgentHarness
from pico_harness.config import ContextBudget, HarnessConfig, RuntimeKind, SafetyPolicy
from pico_harness.context import ContextItem, ContextManager, PromptCache, estimate_tokens
from pico_harness.eval import BenchmarkRunner, builtin_cases, report_to_json, report_to_text
from pico_harness.memory import MemoryStore, file_checksum
from pico_harness.models import (
    AnthropicMessagesBackend,
    BackendError,
    EchoBackend,
    Message,
    ModelResponse,
    OpenAIChatBackend,
    ReplayBackend,
    ToolCall,
    create_backend,
    response_from_json,
    response_to_json,
)
from pico_harness.tools import RuntimeContext, ToolResult, ToolState, ToolRegistry, build_default_registry, redact
from pico_harness.cli import main
from pico_harness.service import AppService, ServiceConfig
from pico_harness.web import build_handler


class ContextTests(unittest.TestCase):
    def test_estimate_tokens(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("abcdefgh"), 2)

    def test_context_budget_skips_low_priority_items(self) -> None:
        manager = ContextManager(ContextBudget(max_input_tokens=40, reserve_output_tokens=10))
        messages = manager.assemble(
            system_prompt="system prompt",
            user_prompt="user prompt",
            context_items=[
                ContextItem("memory", "high", "x" * 30, importance=2.0),
                ContextItem("memory", "low", "y" * 80, importance=0.1),
            ],
        )
        joined = "\n".join(message.content for message in messages)
        self.assertIn("[memory] high", joined)
        self.assertIn("Context budget note", joined)
        self.assertNotIn("[memory] low", joined)

    def test_prompt_cache_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = PromptCache(Path(tmp) / "cache.json")
            messages = [Message("user", "hello")]
            response = ModelResponse(text="world", backend="echo")
            cache.set(messages, [], response)
            loaded = PromptCache(Path(tmp) / "cache.json").get(messages, [])
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertTrue(loaded.cached)
            self.assertEqual(loaded.text, "world")


class MemoryTests(unittest.TestCase):
    def test_add_and_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "memory.jsonl")
            store.add("Context pruning for prompt budget", scope="task", tags=["budget"])
            store.add("Unrelated item", scope="session")
            results = store.recall("budget pruning", limit=2)
            self.assertEqual(len(results), 1)
            self.assertIn("Context pruning", results[0].text)

    def test_freshness_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "note.txt"
            path.write_text("alpha", encoding="utf-8")
            checksum = file_checksum(path)
            store = MemoryStore()
            record = store.add("summary", scope="file", source=str(path), checksum=checksum)
            self.assertEqual(store.freshness(record), "fresh")
            path.write_text("beta", encoding="utf-8")
            self.assertEqual(store.freshness(record), "stale")


class ToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.registry = build_default_registry()
        self.runtime = RuntimeContext(config=HarnessConfig(workspace_root=self.root), memory=MemoryStore())
        self.state = ToolState()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_list_files_reads_workspace(self) -> None:
        (self.root / "a.txt").write_text("x", encoding="utf-8")
        result = self.registry.dispatch("list_files", {"path": "."}, self.runtime, self.state)
        self.assertTrue(result.ok)
        self.assertIn("a.txt", result.text)

    def test_list_files_missing_path(self) -> None:
        result = self.registry.dispatch("list_files", {"path": "missing"}, self.runtime, self.state)
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "not_found")

    def test_read_file(self) -> None:
        (self.root / "a.txt").write_text("hello", encoding="utf-8")
        result = self.registry.dispatch("read_file", {"path": "a.txt"}, self.runtime, self.state)
        self.assertTrue(result.ok)
        self.assertEqual(result.text, "hello")

    def test_search_text(self) -> None:
        (self.root / "a.txt").write_text("hello budget", encoding="utf-8")
        result = self.registry.dispatch("search_text", {"pattern": "budget"}, self.runtime, self.state)
        self.assertTrue(result.ok)
        self.assertIn("a.txt", result.text)

    def test_write_requires_approval(self) -> None:
        result = self.registry.dispatch("write_file", {"path": "a.txt", "content": "x", "approved": False}, self.runtime, self.state)
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "approval_required")

    def test_write_file_success(self) -> None:
        result = self.registry.dispatch("write_file", {"path": "a.txt", "content": "x", "approved": True}, self.runtime, self.state)
        self.assertTrue(result.ok)
        self.assertEqual((self.root / "a.txt").read_text(encoding="utf-8"), "x")

    def test_replace_text_success(self) -> None:
        (self.root / "a.txt").write_text("hello world", encoding="utf-8")
        result = self.registry.dispatch(
            "replace_text",
            {"path": "a.txt", "old": "world", "new": "mars", "approved": True},
            self.runtime,
            self.state,
        )
        self.assertTrue(result.ok)
        self.assertEqual((self.root / "a.txt").read_text(encoding="utf-8"), "hello mars")

    def test_replace_missing_old_text(self) -> None:
        (self.root / "a.txt").write_text("hello", encoding="utf-8")
        result = self.registry.dispatch(
            "replace_text",
            {"path": "a.txt", "old": "world", "new": "mars", "approved": True},
            self.runtime,
            self.state,
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "not_found")

    def test_read_only_blocks_writes(self) -> None:
        runtime = RuntimeContext(
            config=HarnessConfig(workspace_root=self.root, runtime_kind=RuntimeKind.READ_ONLY),
            memory=MemoryStore(),
        )
        result = self.registry.dispatch("write_file", {"path": "a.txt", "content": "x", "approved": True}, runtime, ToolState())
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "read_only_violation")

    def test_path_escape_is_blocked(self) -> None:
        result = self.registry.dispatch("read_file", {"path": "../secret.txt"}, self.runtime, self.state)
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "security_violation")

    def test_blocked_sensitive_path(self) -> None:
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config").write_text("secret", encoding="utf-8")
        result = self.registry.dispatch("read_file", {"path": ".git/config"}, self.runtime, self.state)
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "security_violation")

    def test_duplicate_call_blocked(self) -> None:
        (self.root / "a.txt").write_text("hello", encoding="utf-8")
        first = self.registry.dispatch("read_file", {"path": "a.txt"}, self.runtime, self.state)
        second = self.registry.dispatch("read_file", {"path": "a.txt"}, self.runtime, self.state)
        self.assertTrue(first.ok)
        self.assertFalse(second.ok)
        self.assertEqual(second.error_code, "repeat_call_blocked")

    def test_invalid_arguments(self) -> None:
        result = self.registry.dispatch("read_file", {"path": 1}, self.runtime, self.state)
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "invalid_arguments")

    def test_unknown_tool(self) -> None:
        result = self.registry.dispatch("missing", {}, self.runtime, self.state)
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "unknown_tool")

    def test_redact_masks_common_secret_shapes(self) -> None:
        text = "token sk-abcdefghijklmnop api_key=secret12345 Bearer abcdefghijklmnop"
        redacted = redact(text)
        self.assertNotIn("sk-abcdefghijklmnop", redacted)
        self.assertIn("[REDACTED]", redacted)

    def test_remember_tool(self) -> None:
        result = self.registry.dispatch("remember", {"text": "note", "scope": "session"}, self.runtime, ToolState())
        self.assertTrue(result.ok)
        self.assertEqual(len(self.runtime.memory.records), 1)

    def test_process_disabled_by_default(self) -> None:
        result = self.registry.dispatch("run_python", {"code": "print(1)", "approved": True}, self.runtime, ToolState())
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "process_disabled")

    def test_process_can_run_when_enabled(self) -> None:
        runtime = RuntimeContext(
            config=HarnessConfig(workspace_root=self.root, safety_policy=SafetyPolicy(allow_process=True)),
            memory=MemoryStore(),
        )
        result = self.registry.dispatch("run_python", {"code": "print(42)", "approved": True}, runtime, ToolState())
        self.assertTrue(result.ok)
        self.assertIn("42", result.text)

    def test_schema_contains_boolean_approval(self) -> None:
        specs = {tool["name"]: tool for tool in self.registry.schemas()}
        self.assertEqual(specs["write_file"]["parameters"]["properties"]["approved"]["type"], "boolean")


class AgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_echo_backend_returns_direct_answer(self) -> None:
        harness = AgentHarness(EchoBackend(), config=HarnessConfig(workspace_root=self.root))
        result = harness.run("hello")
        self.assertTrue(result.success)
        self.assertEqual(result.output, "echo: hello")

    def test_tool_call_flow_reaches_final_answer(self) -> None:
        (self.root / "a.txt").write_text("alpha", encoding="utf-8")
        backend = ReplayBackend(
            [
                {"tool_calls": [{"name": "read_file", "arguments": {"path": "a.txt"}}]},
                "The file says alpha",
            ]
        )
        harness = AgentHarness(backend, config=HarnessConfig(workspace_root=self.root))
        result = harness.run("read a.txt")
        self.assertTrue(result.success)
        self.assertEqual(result.tool_steps, 1)
        self.assertIn("alpha", result.output)

    def test_read_only_violation_sets_failure_category(self) -> None:
        backend = ReplayBackend(
            [
                {"tool_calls": [{"name": "write_file", "arguments": {"path": "a.txt", "content": "x", "approved": True}}]},
                "blocked",
            ]
        )
        harness = AgentHarness(
            backend,
            config=HarnessConfig(workspace_root=self.root, runtime_kind=RuntimeKind.READ_ONLY),
        )
        result = harness.run("write a.txt")
        self.assertTrue(result.success)
        self.assertEqual(result.failure_category, "read_only_violation")

    def test_attempt_limit_failure(self) -> None:
        backend = ReplayBackend([{"tool_calls": [{"name": "remember", "arguments": {"text": "x", "scope": "session"}}]}] * 10)
        harness = AgentHarness(
            backend,
            config=HarnessConfig(workspace_root=self.root, max_attempts=2),
        )
        result = harness.run("loop")
        self.assertFalse(result.success)
        self.assertEqual(result.failure_category, "attempt_limit")

    def test_tool_step_limit_failure(self) -> None:
        backend = ReplayBackend(
            [
                {
                    "tool_calls": [
                        {"name": "remember", "arguments": {"text": "1", "scope": "session"}},
                        {"name": "remember", "arguments": {"text": "2", "scope": "session"}},
                    ]
                },
                "done",
            ]
        )
        harness = AgentHarness(
            backend,
            config=HarnessConfig(
                workspace_root=self.root,
                safety_policy=SafetyPolicy(max_tool_steps=1),
            ),
        )
        result = harness.run("two remembers")
        self.assertFalse(result.success)
        self.assertEqual(result.failure_category, "tool_step_limit")

    def test_memory_recall_becomes_context(self) -> None:
        memory = MemoryStore()
        memory.add("Useful fact about parser budget", scope="task", tags=["budget"])
        harness = AgentHarness(EchoBackend(), config=HarnessConfig(workspace_root=self.root), memory=memory)
        result = harness.run("budget")
        self.assertTrue(result.success)

    def test_cache_prevents_second_backend_call(self) -> None:
        class CountingBackend(EchoBackend):
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages, tools=None):
                self.calls += 1
                return super().complete(messages, tools)

        with tempfile.TemporaryDirectory() as tmp:
            backend = CountingBackend()
            cache = PromptCache(Path(tmp) / "cache.json")
            harness = AgentHarness(backend, config=HarnessConfig(workspace_root=self.root), prompt_cache=cache)
            first = harness.run("cached")
            second = harness.run("cached")
            self.assertTrue(first.success)
            self.assertTrue(second.success)
            self.assertEqual(backend.calls, 1)


class BenchmarkTests(unittest.TestCase):
    def test_builtin_benchmarks_pass(self) -> None:
        report = BenchmarkRunner().run()
        self.assertEqual(len(report.cases), 6)
        self.assertEqual(report.pass_rate, 1.0)

    def test_builtin_cases_exist(self) -> None:
        cases = builtin_cases()
        self.assertEqual(len(cases), 6)
        self.assertTrue(any(case.name == "read_only_blocks_write" for case in cases))


class CliTests(unittest.TestCase):
    def test_memory_add_and_recall_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            memory_path = Path(tmp) / "memory.jsonl"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = main(["memory", "add", "remember this", "--scope", "session", "--memory", str(memory_path)])
            self.assertEqual(exit_code, 0)
            record_id = output.getvalue().strip()
            self.assertTrue(record_id)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = main(["memory", "recall", "remember", "--memory", str(memory_path)])
            self.assertEqual(exit_code, 0)
            self.assertIn("remember this", output.getvalue())

    def test_run_cli_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = main(["run", "--prompt", "hello", "--backend", "echo", "--workspace", tmp, "--json"])
            self.assertEqual(exit_code, 0)
            data = json.loads(output.getvalue())
            self.assertEqual(data["output"], "echo: hello")

    def test_bench_cli_text(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(["bench"])
        self.assertEqual(exit_code, 0)
        self.assertIn("pass_rate=", output.getvalue())

    def test_serve_cli_requires_manual_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch("pico_harness.cli.serve_web_console", return_value=0) as mocked:
                exit_code = main(["serve", "--workspace", tmp, "--port", "9000"])
        self.assertEqual(exit_code, 0)
        mocked.assert_called_once()


class ServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.service = AppService(
            ServiceConfig(
                workspace_root=self.root,
                memory_path=self.root / ".pico" / "memory.jsonl",
                cache_path=self.root / ".pico" / "cache.json",
            )
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_status_reports_registry_info(self) -> None:
        status = self.service.status()
        self.assertEqual(status["tool_count"], 7)
        self.assertIn("echo", status["providers"])
        self.assertEqual(status["benchmark_cases"], 6)

    def test_run_prompt_returns_result_payload(self) -> None:
        result = self.service.run_prompt(prompt="hello", backend="echo", runtime="writable")
        self.assertTrue(result["success"])
        self.assertEqual(result["output"], "echo: hello")

    def test_add_and_recall_memory(self) -> None:
        item = self.service.add_memory(text="budget memo", scope="task", tags=["budget"])
        self.assertEqual(item["scope"], "task")
        recalled = self.service.recall_memory(query="budget", limit=5)
        self.assertEqual(len(recalled), 1)
        self.assertIn("budget memo", recalled[0]["text"])

    def test_recall_recent_without_query(self) -> None:
        self.service.add_memory(text="first", scope="session")
        self.service.add_memory(text="second", scope="session")
        recalled = self.service.recall_memory(query="", limit=1)
        self.assertEqual(len(recalled), 1)
        self.assertEqual(recalled[0]["text"], "second")

    def test_run_benchmark_payload(self) -> None:
        report = self.service.run_benchmark()
        self.assertEqual(len(report["cases"]), 6)
        self.assertEqual(report["pass_rate"], 1.0)


class WebTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.service = AppService(
            ServiceConfig(
                workspace_root=self.root,
                memory_path=self.root / ".pico" / "memory.jsonl",
                cache_path=self.root / ".pico" / "cache.json",
            )
        )
        self.handler_cls = build_handler(self.service)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_handler_get_state(self) -> None:
        payloads: list[tuple[HTTPStatus, dict]] = []

        class FakeGetHandler(self.handler_cls):
            def __init__(self):
                pass

            def _send_json(self, payload, *, status=HTTPStatus.OK):
                payloads.append((status, payload))

            def _send_asset(self, name, content_type):
                raise AssertionError("asset route not expected")

            def send_error(self, code, message=None):
                raise AssertionError(f"unexpected error {code} {message}")

        handler = FakeGetHandler()
        handler.path = "/api/state"
        handler.do_GET()
        self.assertEqual(payloads[0][0], HTTPStatus.OK)
        self.assertEqual(payloads[0][1]["tool_count"], 7)

    def test_handler_post_run(self) -> None:
        payloads: list[tuple[HTTPStatus, dict]] = []

        class FakePostHandler(self.handler_cls):
            def __init__(self):
                pass

            def _read_json(self):
                return {"prompt": "hello", "backend": "echo", "runtime": "writable"}

            def _send_json(self, payload, *, status=HTTPStatus.OK):
                payloads.append((status, payload))

            def send_error(self, code, message=None):
                raise AssertionError(f"unexpected error {code} {message}")

        handler = FakePostHandler()
        handler.path = "/api/run"
        handler.do_POST()
        self.assertEqual(payloads[0][0], HTTPStatus.OK)
        self.assertEqual(payloads[0][1]["output"], "echo: hello")

    def test_handler_post_memory(self) -> None:
        payloads: list[tuple[HTTPStatus, dict]] = []

        class FakeMemoryHandler(self.handler_cls):
            def __init__(self):
                pass

            def _read_json(self):
                return {"text": "trace note", "scope": "session", "tags": ["trace"]}

            def _send_json(self, payload, *, status=HTTPStatus.OK):
                payloads.append((status, payload))

            def send_error(self, code, message=None):
                raise AssertionError(f"unexpected error {code} {message}")

        handler = FakeMemoryHandler()
        handler.path = "/api/memory"
        handler.do_POST()
        self.assertEqual(payloads[0][0], HTTPStatus.CREATED)
        self.assertEqual(payloads[0][1]["text"], "trace note")

    def test_handler_invalid_backend_returns_bad_request(self) -> None:
        payloads: list[tuple[HTTPStatus, dict]] = []

        class FakeBadHandler(self.handler_cls):
            def __init__(self):
                pass

            def _read_json(self):
                return {"prompt": "hello", "backend": "missing", "runtime": "writable"}

            def _send_json(self, payload, *, status=HTTPStatus.OK):
                payloads.append((status, payload))

            def send_error(self, code, message=None):
                raise AssertionError(f"unexpected error {code} {message}")

        handler = FakeBadHandler()
        handler.path = "/api/run"
        handler.do_POST()
        self.assertEqual(payloads[0][0], HTTPStatus.BAD_REQUEST)
        self.assertIn("Unknown backend", payloads[0][1]["error"])


class GeneratedCoverageTests(unittest.TestCase):
    pass


def _make_estimate_case(length: int):
    def test(self) -> None:
        text = "x" * length
        expected = max(1, (len(text) + 3) // 4)
        self.assertEqual(estimate_tokens(text), expected)

    return test


def _make_memory_case(primary: str, primary_tags: list[str], secondary: str, query: str, expected: str):
    def test(self) -> None:
        store = MemoryStore()
        store.add(primary, scope="task", tags=primary_tags)
        store.add(secondary, scope="session", tags=["other"])
        results = store.recall(query, limit=1)
        self.assertEqual(len(results), 1)
        self.assertIn(expected, results[0].text)

    return test


def _make_redaction_case(secret_text: str, hidden_fragment: str):
    def test(self) -> None:
        redacted = redact(secret_text)
        self.assertNotIn(hidden_fragment, redacted)
        self.assertIn("[REDACTED]", redacted)

    return test


def _make_model_case(kind: str):
    def test(self) -> None:
        if kind == "factory_echo":
            self.assertIsInstance(create_backend("echo"), EchoBackend)
        elif kind == "factory_openai":
            self.assertIsInstance(create_backend("openai", "gpt-4.1-mini"), OpenAIChatBackend)
        elif kind == "factory_anthropic":
            self.assertIsInstance(create_backend("anthropic", "claude-3-5-sonnet-latest"), AnthropicMessagesBackend)
        elif kind == "factory_unknown":
            with self.assertRaises(ValueError):
                create_backend("missing")
        elif kind == "replay_string":
            backend = ReplayBackend(["hello"])
            result = backend.complete([Message("user", "hi")])
            self.assertEqual(result.text, "hello")
        elif kind == "replay_tool_call":
            backend = ReplayBackend([{"tool_calls": [{"name": "read_file", "arguments": {"path": "a.txt"}}]}])
            result = backend.complete([Message("user", "hi")])
            self.assertEqual(result.tool_calls[0].name, "read_file")
        elif kind == "replay_exhaustion":
            backend = ReplayBackend(["first"])
            backend.complete([Message("user", "hi")])
            result = backend.complete([Message("user", "hi")])
            self.assertEqual(result.text, "replay complete")
        elif kind == "response_round_trip":
            raw = response_to_json(ModelResponse(text="ok", tool_calls=(ToolCall(name="remember", arguments={"text": "x"}),), backend="replay"))
            hydrated = response_from_json(raw)
            self.assertEqual(hydrated.text, "ok")
            self.assertEqual(hydrated.tool_calls[0].name, "remember")
        elif kind == "openai_missing_key":
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaises(BackendError):
                    OpenAIChatBackend("gpt-4.1-mini").complete([Message("user", "hi")])
        elif kind == "anthropic_missing_key":
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaises(BackendError):
                    AnthropicMessagesBackend("claude-3-5-sonnet-latest").complete([Message("user", "hi")])
        else:  # pragma: no cover
            raise AssertionError(kind)

    return test


def _make_benchmark_case(kind: str):
    def test(self) -> None:
        cases = builtin_cases()
        if kind.startswith("case_"):
            index = int(kind.split("_", 1)[1])
            report = BenchmarkRunner((cases[index],)).run()
            self.assertEqual(report.pass_rate, 1.0)
            self.assertEqual(report.cases[0].name, cases[index].name)
        elif kind == "report_text":
            report = BenchmarkRunner().run()
            text = report_to_text(report)
            self.assertIn("pass_rate=", text)
            self.assertIn("direct_answer", text)
        elif kind == "report_json":
            report = BenchmarkRunner().run()
            data = json.loads(report_to_json(report))
            self.assertIn("pass_rate", data)
            self.assertEqual(len(data["cases"]), 6)
        elif kind == "attempts_average":
            report = BenchmarkRunner().run()
            self.assertGreaterEqual(report.attempts, 1.0)
        elif kind == "read_only_failure":
            case = next(item for item in cases if item.name == "read_only_blocks_write")
            report = BenchmarkRunner((case,)).run()
            self.assertEqual(report.cases[0].failure_category, "read_only_violation")
        else:  # pragma: no cover
            raise AssertionError(kind)

    return test


for index, length in enumerate([1, 2, 3, 4, 5, 8, 16, 32, 64, 128], start=1):
    setattr(GeneratedCoverageTests, f"test_generated_token_estimate_{index:02d}", _make_estimate_case(length))


for index, (primary, tags, secondary, query, expected) in enumerate(
    [
        ("prompt budget pruning", ["budget"], "tool call trace", "budget", "budget"),
        ("structured memory freshness", ["memory"], "shell execution", "freshness", "freshness"),
        ("runtime safety approval", ["safety"], "context manager", "approval", "approval"),
        ("file summary retrieval", ["file"], "benchmark suite", "summary", "summary"),
        ("duplicate tool blocking", ["tool"], "anthropic provider", "duplicate", "duplicate"),
        ("openai backend config", ["backend"], "session notes", "backend", "backend"),
        ("ephemeral workspace isolation", ["runtime"], "write file", "workspace", "workspace"),
        ("prompt cache hash", ["cache"], "search text", "cache", "cache"),
        ("benchmark pass rate", ["benchmark"], "replace text", "pass rate", "pass rate"),
        ("secret redaction output", ["security"], "list files", "redaction", "redaction"),
    ],
    start=1,
):
    setattr(GeneratedCoverageTests, f"test_generated_memory_recall_{index:02d}", _make_memory_case(primary, tags, secondary, query, expected))


for index, (text, hidden) in enumerate(
    [
        ("sk-abcdefghijklmnop", "sk-abcdefghijklmnop"),
        ("Bearer abcdefghijklmnop", "abcdefghijklmnop"),
        ("api_key=secret12345", "secret12345"),
        ("password=hunter2", "hunter2"),
        ("prefix sk-qrstuvwxyz123456 suffix", "sk-qrstuvwxyz123456"),
        ("API_KEY: VALUE12345678", "VALUE12345678"),
        ("bearer ZXCVBNMASDFGHJKL", "ZXCVBNMASDFGHJKL"),
        ("Password = pa55word", "pa55word"),
        ("credentials api-key=token123456", "token123456"),
        ("token bearer abc.def.ghi.jklmnop", "abc.def.ghi.jklmnop"),
    ],
    start=1,
):
    setattr(GeneratedCoverageTests, f"test_generated_redaction_{index:02d}", _make_redaction_case(text, hidden))


for index, kind in enumerate(
    [
        "factory_echo",
        "factory_openai",
        "factory_anthropic",
        "factory_unknown",
        "replay_string",
        "replay_tool_call",
        "replay_exhaustion",
        "response_round_trip",
        "openai_missing_key",
        "anthropic_missing_key",
    ],
    start=1,
):
    setattr(GeneratedCoverageTests, f"test_generated_model_{index:02d}", _make_model_case(kind))


for index, kind in enumerate(
    [
        "case_0",
        "case_1",
        "case_2",
        "case_3",
        "case_4",
        "case_5",
        "report_text",
        "report_json",
        "attempts_average",
        "read_only_failure",
    ],
    start=1,
):
    setattr(GeneratedCoverageTests, f"test_generated_benchmark_{index:02d}", _make_benchmark_case(kind))
