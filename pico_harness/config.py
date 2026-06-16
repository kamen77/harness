"""Configuration objects for Pico Harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class RuntimeKind(str, Enum):
    """Supported runtime isolation modes."""

    READ_ONLY = "read_only"
    WRITABLE = "writable"
    EPHEMERAL = "ephemeral"


@dataclass(frozen=True)
class ContextBudget:
    """Prompt budget configuration."""

    max_input_tokens: int = 6000
    reserve_output_tokens: int = 1000
    min_item_tokens: int = 32

    @property
    def usable_input_tokens(self) -> int:
        return max(1, self.max_input_tokens - self.reserve_output_tokens)


@dataclass(frozen=True)
class SafetyPolicy:
    """Runtime safety controls for tool execution."""

    high_risk_tools: tuple[str, ...] = ("write_file", "replace_text", "run_python")
    allow_process: bool = False
    repeat_call_limit: int = 1
    max_tool_steps: int = 20
    max_tool_output_chars: int = 12000
    blocked_path_parts: tuple[str, ...] = (".git", ".ssh", ".aws", ".env")


@dataclass(frozen=True)
class HarnessConfig:
    """Top-level harness configuration."""

    workspace_root: Path = field(default_factory=Path.cwd)
    runtime_kind: RuntimeKind = RuntimeKind.WRITABLE
    context_budget: ContextBudget = field(default_factory=ContextBudget)
    safety_policy: SafetyPolicy = field(default_factory=SafetyPolicy)
    max_attempts: int = 6

    def normalized_root(self) -> Path:
        return self.workspace_root.expanduser().resolve()

