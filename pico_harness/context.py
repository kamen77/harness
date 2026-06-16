"""Context budgeting and prompt cache."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import ContextBudget
from .models import Message, ModelResponse, response_from_json, response_to_json


@dataclass(frozen=True)
class ContextItem:
    kind: str
    title: str
    content: str
    importance: float = 1.0
    updated_at: float = field(default_factory=time.time)

    def render(self) -> str:
        return f"[{self.kind}] {self.title}\n{self.content}"


def estimate_tokens(text: str) -> int:
    """Small deterministic token estimator for budget decisions."""

    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class ContextManager:
    """Builds model messages under a token budget."""

    def __init__(self, budget: ContextBudget):
        self.budget = budget

    def assemble(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        context_items: Iterable[ContextItem] = (),
        history: Sequence[Message] = (),
    ) -> list[Message]:
        base = [
            Message("system", system_prompt),
            *history,
            Message("user", user_prompt),
        ]
        base_cost = sum(estimate_tokens(message.content) for message in base)
        remaining = self.budget.usable_input_tokens - base_cost
        ranked = sorted(
            context_items,
            key=lambda item: (item.importance, item.updated_at),
            reverse=True,
        )
        included: list[ContextItem] = []
        skipped: list[ContextItem] = []
        for item in ranked:
            cost = estimate_tokens(item.render())
            if cost <= remaining:
                included.append(item)
                remaining -= cost
            else:
                skipped.append(item)
        context_messages = [Message("system", item.render()) for item in included]
        if skipped:
            skipped_titles = ", ".join(f"{item.kind}:{item.title}" for item in skipped[:8])
            if len(skipped) > 8:
                skipped_titles += f", +{len(skipped) - 8} more"
            context_messages.append(
                Message(
                    "system",
                    "Context budget note: omitted lower-priority items: " + skipped_titles,
                )
            )
        return [base[0], *context_messages, *base[1:]]


class PromptCache:
    """File-backed prompt cache keyed by messages and tool schemas."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self._items: dict[str, dict[str, Any]] = {}
        if self.path and self.path.exists():
            try:
                self._items = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._items = {}

    @staticmethod
    def key(messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None = None) -> str:
        payload = {
            "messages": [message.as_dict() for message in messages],
            "tools": tools or [],
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None = None) -> ModelResponse | None:
        item = self._items.get(self.key(messages, tools))
        if item is None:
            return None
        return response_from_json(item).with_cache_flag()

    def set(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None,
        response: ModelResponse,
    ) -> None:
        self._items[self.key(messages, tools)] = response_to_json(response)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._items, ensure_ascii=False, indent=2), encoding="utf-8")
