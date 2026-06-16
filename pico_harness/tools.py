"""Tool registry and built-in tools."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import HarnessConfig, RuntimeKind
from .memory import MemoryStore


SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{16,}"),
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)(password\s*[:=]\s*)[^\s]+"),
)


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    text: str
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None


@dataclass(frozen=True)
class RuntimeContext:
    config: HarnessConfig
    memory: MemoryStore = field(default_factory=MemoryStore)
    ephemeral_root: Path | None = None

    @property
    def root(self) -> Path:
        if self.config.runtime_kind == RuntimeKind.EPHEMERAL:
            if self.ephemeral_root is None:
                raise RuntimeError("ephemeral runtime requires an ephemeral_root")
            return self.ephemeral_root.resolve()
        return self.config.normalized_root()


@dataclass
class ToolState:
    calls: dict[str, int] = field(default_factory=dict)


ToolHandler = Callable[[dict[str, Any], RuntimeContext], ToolResult]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, type]
    handler: ToolHandler
    read_only: bool = True
    high_risk: bool = False

    def schema(self) -> dict[str, Any]:
        properties = {
            name: {"type": _json_type(expected)}
            for name, expected in self.parameters.items()
        }
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": [name for name in self.parameters if name != "approved"],
                "additionalProperties": True,
            },
        }

    def validate(self, arguments: dict[str, Any]) -> str | None:
        for name, expected in self.parameters.items():
            if name not in arguments:
                if name == "approved":
                    continue
                return f"missing parameter: {name}"
            if not isinstance(arguments[name], expected):
                return f"invalid parameter {name}: expected {expected.__name__}"
        return None


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def schemas(self) -> list[dict[str, Any]]:
        return [spec.schema() for spec in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def dispatch(
        self,
        name: str,
        arguments: dict[str, Any],
        runtime: RuntimeContext,
        state: ToolState,
    ) -> ToolResult:
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(False, f"Unknown tool: {name}", error_code="unknown_tool")
        call_key = _call_key(name, arguments)
        count = state.calls.get(call_key, 0)
        if count >= runtime.config.safety_policy.repeat_call_limit:
            return ToolResult(False, f"Repeated tool call blocked: {name}", error_code="repeat_call_blocked")
        state.calls[call_key] = count + 1
        validation_error = spec.validate(arguments)
        if validation_error:
            return ToolResult(False, validation_error, error_code="invalid_arguments")
        if runtime.config.runtime_kind == RuntimeKind.READ_ONLY and not spec.read_only:
            return ToolResult(False, f"Tool not allowed in read_only runtime: {name}", error_code="read_only_violation")
        if spec.high_risk and not bool(arguments.get("approved")):
            return ToolResult(False, f"Tool requires explicit approval: {name}", error_code="approval_required")
        try:
            result = spec.handler(dict(arguments), runtime)
        except ToolSecurityError as exc:
            return ToolResult(False, str(exc), error_code="security_violation")
        except Exception as exc:  # pragma: no cover - defensive boundary
            return ToolResult(False, f"{type(exc).__name__}: {exc}", error_code="tool_error")
        return ToolResult(
            ok=result.ok,
            text=redact(result.text[: runtime.config.safety_policy.max_tool_output_chars]),
            data=result.data,
            error_code=result.error_code,
        )


class ToolSecurityError(RuntimeError):
    """Raised when a tool attempts to cross a safety boundary."""


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolSpec("list_files", "List files in the workspace.", {"path": str}, list_files))
    registry.register(ToolSpec("read_file", "Read a UTF-8 text file.", {"path": str}, read_file))
    registry.register(ToolSpec("search_text", "Search text files for a pattern.", {"pattern": str}, search_text))
    registry.register(
        ToolSpec("write_file", "Write a UTF-8 text file.", {"path": str, "content": str, "approved": bool}, write_file, read_only=False, high_risk=True)
    )
    registry.register(
        ToolSpec("replace_text", "Replace text inside a file.", {"path": str, "old": str, "new": str, "approved": bool}, replace_text, read_only=False, high_risk=True)
    )
    registry.register(
        ToolSpec("run_python", "Run Python code in the workspace.", {"code": str, "approved": bool}, run_python, read_only=False, high_risk=True)
    )
    registry.register(ToolSpec("remember", "Store structured memory.", {"text": str, "scope": str}, remember, read_only=True))
    return registry


def list_files(arguments: dict[str, Any], runtime: RuntimeContext) -> ToolResult:
    root = runtime.root
    start = resolve_workspace_path(root, arguments["path"], runtime.config)
    if not start.exists():
        return ToolResult(False, f"Path not found: {arguments['path']}", error_code="not_found")
    if start.is_file():
        files = [] if _is_blocked_path(start, runtime.config) else [start]
    else:
        files = [path for path in start.rglob("*") if path.is_file() and not _is_blocked_path(path, runtime.config)]
    rels = [str(path.relative_to(root)).replace(os.sep, "/") for path in sorted(files)[:200]]
    return ToolResult(True, json.dumps(rels, ensure_ascii=False), {"files": rels})


def read_file(arguments: dict[str, Any], runtime: RuntimeContext) -> ToolResult:
    path = resolve_workspace_path(runtime.root, arguments["path"], runtime.config)
    if not path.exists() or not path.is_file():
        return ToolResult(False, f"File not found: {arguments['path']}", error_code="not_found")
    return ToolResult(True, path.read_text(encoding="utf-8", errors="replace"), {"path": str(path)})


def search_text(arguments: dict[str, Any], runtime: RuntimeContext) -> ToolResult:
    pattern = arguments["pattern"]
    regex = re.compile(re.escape(pattern), re.IGNORECASE)
    matches: list[dict[str, Any]] = []
    for path in runtime.root.rglob("*"):
        if not path.is_file() or _is_blocked_path(path, runtime.config):
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for index, line in enumerate(lines, start=1):
            if regex.search(line):
                rel = str(path.relative_to(runtime.root)).replace(os.sep, "/")
                matches.append({"path": rel, "line": index, "text": line.strip()})
                if len(matches) >= 100:
                    return ToolResult(True, json.dumps(matches, ensure_ascii=False), {"matches": matches})
    return ToolResult(True, json.dumps(matches, ensure_ascii=False), {"matches": matches})


def write_file(arguments: dict[str, Any], runtime: RuntimeContext) -> ToolResult:
    path = resolve_workspace_path(runtime.root, arguments["path"], runtime.config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(arguments["content"], encoding="utf-8")
    return ToolResult(True, f"Wrote {path.relative_to(runtime.root)}", {"path": str(path)})


def replace_text(arguments: dict[str, Any], runtime: RuntimeContext) -> ToolResult:
    path = resolve_workspace_path(runtime.root, arguments["path"], runtime.config)
    if not path.exists():
        return ToolResult(False, f"File not found: {arguments['path']}", error_code="not_found")
    content = path.read_text(encoding="utf-8")
    if arguments["old"] not in content:
        return ToolResult(False, "Old text not found", error_code="not_found")
    updated = content.replace(arguments["old"], arguments["new"], 1)
    path.write_text(updated, encoding="utf-8")
    return ToolResult(True, f"Replaced text in {path.relative_to(runtime.root)}", {"path": str(path)})


def run_python(arguments: dict[str, Any], runtime: RuntimeContext) -> ToolResult:
    if not runtime.config.safety_policy.allow_process:
        return ToolResult(False, "Process execution disabled by safety policy", error_code="process_disabled")
    completed = subprocess.run(
        [sys.executable, "-I", "-c", arguments["code"]],
        cwd=runtime.root,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    text = completed.stdout + completed.stderr
    return ToolResult(completed.returncode == 0, text, {"returncode": completed.returncode}, None if completed.returncode == 0 else "process_failed")


def remember(arguments: dict[str, Any], runtime: RuntimeContext) -> ToolResult:
    tags = tuple(arguments.get("tags", ()))
    record = runtime.memory.add(arguments["text"], scope=arguments["scope"], tags=tags)
    return ToolResult(True, f"Remembered {record.id}", {"id": record.id})


def resolve_workspace_path(root: Path, raw_path: str, config: HarnessConfig) -> Path:
    root = root.resolve()
    path = Path(raw_path)
    if not path.is_absolute():
        path = root / path
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ToolSecurityError(f"Path escapes workspace: {raw_path}") from exc
    if _is_blocked_path(resolved, config):
        raise ToolSecurityError(f"Blocked sensitive path: {raw_path}")
    return resolved


def _is_blocked_path(path: Path, config: HarnessConfig) -> bool:
    parts = {part.lower() for part in path.parts}
    return any(block.lower() in parts or path.name.lower() == block.lower() for block in config.safety_policy.blocked_path_parts)


def redact(text: str) -> str:
    redacted = text
    for pattern in SECRET_PATTERNS:
        redacted = pattern.sub(lambda match: (match.group(1) if match.lastindex else "") + "[REDACTED]", redacted)
    return redacted


def _call_key(name: str, arguments: dict[str, Any]) -> str:
    return json.dumps({"name": name, "arguments": arguments}, sort_keys=True, default=str)


def _json_type(expected: type) -> str:
    if expected is str:
        return "string"
    if expected is bool:
        return "boolean"
    if expected in (int, float):
        return "number"
    if expected is list:
        return "array"
    return "object"


def make_ephemeral_runtime(config: HarnessConfig, memory: MemoryStore | None = None) -> RuntimeContext:
    root = Path(tempfile.mkdtemp(prefix="pico-harness-")).resolve()
    return RuntimeContext(config=config, memory=memory or MemoryStore(), ephemeral_root=root)
