"""Agent orchestration loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .audit import AuditTrace
from .config import HarnessConfig
from .context import ContextItem, ContextManager, PromptCache
from .memory import MemoryStore
from .models import Message, ModelBackend, ModelResponse
from .tools import RuntimeContext, ToolRegistry, ToolState, build_default_registry, make_ephemeral_runtime


DEFAULT_SYSTEM_PROMPT = (
    "You are Pico Harness, a local code-agent runtime. Use tools only when useful, "
    "respect workspace boundaries, and produce concise final answers."
)


@dataclass(frozen=True)
class AgentResult:
    success: bool
    output: str
    attempts: int
    tool_steps: int
    failure_category: str | None
    trace: AuditTrace

    def as_dict(self) -> dict:
        return {
            "success": self.success,
            "output": self.output,
            "attempts": self.attempts,
            "tool_steps": self.tool_steps,
            "failure_category": self.failure_category,
            "trace": self.trace.as_dict(),
        }


class AgentHarness:
    def __init__(
        self,
        backend: ModelBackend,
        *,
        config: HarnessConfig | None = None,
        registry: ToolRegistry | None = None,
        memory: MemoryStore | None = None,
        prompt_cache: PromptCache | None = None,
    ):
        self.backend = backend
        self.config = config or HarnessConfig()
        self.registry = registry or build_default_registry()
        self.memory = memory or MemoryStore()
        self.prompt_cache = prompt_cache

    def run(
        self,
        prompt: str,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        context_items: Sequence[ContextItem] = (),
    ) -> AgentResult:
        trace = AuditTrace()
        history: list[Message] = []
        state = ToolState()
        context = ContextManager(self.config.context_budget)
        runtime = self._runtime()
        tools = self.registry.schemas()

        recalled = [
            ContextItem(kind=f"memory:{record.scope}", title=record.id, content=record.text, importance=record.importance)
            for record in self.memory.recall(prompt, limit=5)
        ]
        all_context = [*recalled, *context_items]

        final_response: ModelResponse | None = None
        for _ in range(self.config.max_attempts):
            trace.attempts += 1
            messages = context.assemble(
                system_prompt=system_prompt,
                user_prompt=prompt,
                context_items=all_context,
                history=history,
            )
            cached_response = self.prompt_cache.get(messages, tools) if self.prompt_cache else None
            if cached_response:
                response = cached_response
                trace.add("model_cache_hit", "Reused cached model response", backend=response.backend)
            else:
                response = self.backend.complete(messages, tools)
                if self.prompt_cache:
                    self.prompt_cache.set(messages, tools, response)
                trace.add("model_call", "Model response received", backend=response.backend, tool_calls=len(response.tool_calls))
            final_response = response
            history.append(Message("assistant", response.text))
            if not response.tool_calls:
                return AgentResult(True, response.text, trace.attempts, trace.tool_steps, trace.failure_category, trace)
            for call in response.tool_calls:
                if trace.tool_steps >= self.config.safety_policy.max_tool_steps:
                    trace.fail("tool_step_limit", "Maximum tool steps reached")
                    return AgentResult(False, response.text, trace.attempts, trace.tool_steps, trace.failure_category, trace)
                trace.tool_steps += 1
                result = self.registry.dispatch(call.name, dict(call.arguments), runtime, state)
                trace.add(
                    "tool_call",
                    f"{call.name}: {'ok' if result.ok else 'error'}",
                    tool=call.name,
                    ok=result.ok,
                    error_code=result.error_code,
                    text=result.text,
                )
                history.append(Message("tool", result.text, name=call.name))
                if not result.ok and result.error_code in {"security_violation", "read_only_violation", "approval_required"}:
                    trace.failure_category = result.error_code
        trace.fail("attempt_limit", "Maximum model attempts reached")
        return AgentResult(
            False,
            final_response.text if final_response else "",
            trace.attempts,
            trace.tool_steps,
            trace.failure_category,
            trace,
        )

    def _runtime(self) -> RuntimeContext:
        if self.config.runtime_kind.value == "ephemeral":
            return make_ephemeral_runtime(self.config, self.memory)
        return RuntimeContext(config=self.config, memory=self.memory)
