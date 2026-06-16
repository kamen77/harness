"""Shared service layer for CLI and web console."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent import AgentHarness
from .config import HarnessConfig, RuntimeKind
from .context import PromptCache
from .eval import BenchmarkRunner
from .memory import MemoryStore
from .models import create_backend
from .tools import build_default_registry


@dataclass(frozen=True)
class ServiceConfig:
    workspace_root: Path
    memory_path: Path
    cache_path: Path


class AppService:
    """Thin orchestration layer shared by the CLI and web UI."""

    def __init__(self, config: ServiceConfig):
        self.config = config
        self.registry = build_default_registry()

    def status(self) -> dict[str, Any]:
        memory = self._memory_store()
        return {
            "workspace_root": str(self.config.workspace_root.resolve()),
            "memory_path": str(self.config.memory_path.resolve()),
            "cache_path": str(self.config.cache_path.resolve()),
            "memory_count": len(memory.records),
            "tool_count": len(self.registry.names()),
            "tools": self.registry.names(),
            "providers": ["echo", "openai", "anthropic"],
            "runtime_modes": [kind.value for kind in RuntimeKind],
            "benchmark_cases": len(BenchmarkRunner().cases),
        }

    def run_prompt(
        self,
        *,
        prompt: str,
        backend: str = "echo",
        model: str | None = None,
        runtime: str = RuntimeKind.WRITABLE.value,
    ) -> dict[str, Any]:
        config = HarnessConfig(
            workspace_root=self.config.workspace_root,
            runtime_kind=RuntimeKind(runtime),
        )
        harness = AgentHarness(
            create_backend(backend, model),
            config=config,
            memory=self._memory_store(),
            prompt_cache=PromptCache(self.config.cache_path),
        )
        return harness.run(prompt).as_dict()

    def run_benchmark(self) -> dict[str, Any]:
        return BenchmarkRunner().run().as_dict()

    def add_memory(
        self,
        *,
        text: str,
        scope: str = "session",
        tags: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        record = self._memory_store().add(text, scope=scope, tags=tags or ())
        return {
            "id": record.id,
            "scope": record.scope,
            "tags": list(record.tags),
            "text": record.text,
        }

    def recall_memory(self, *, query: str, limit: int = 8) -> list[dict[str, Any]]:
        store = self._memory_store()
        records = store.recall(query, limit=limit) if query.strip() else list(reversed(store.records[-limit:]))
        return [
            {
                "id": record.id,
                "scope": record.scope,
                "tags": list(record.tags),
                "text": record.text,
                "source": record.source,
                "updated_at": record.updated_at,
                "freshness": store.freshness(record, self.config.workspace_root),
            }
            for record in records
        ]

    def _memory_store(self) -> MemoryStore:
        return MemoryStore(self.config.memory_path)

