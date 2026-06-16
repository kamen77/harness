"""Audit trace primitives."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TraceEvent:
    kind: str
    message: str
    detail: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "message": self.message,
            "detail": self.detail,
            "timestamp": self.timestamp,
        }


@dataclass
class AuditTrace:
    events: list[TraceEvent] = field(default_factory=list)
    attempts: int = 0
    tool_steps: int = 0
    failure_category: str | None = None

    def add(self, kind: str, message: str, **detail: Any) -> None:
        self.events.append(TraceEvent(kind=kind, message=message, detail=detail))

    def fail(self, category: str, message: str, **detail: Any) -> None:
        self.failure_category = category
        self.add("failure", message, category=category, **detail)

    def as_dict(self) -> dict[str, Any]:
        return {
            "attempts": self.attempts,
            "tool_steps": self.tool_steps,
            "failure_category": self.failure_category,
            "events": [event.as_dict() for event in self.events],
        }

    def summary(self) -> dict[str, Any]:
        return {
            "attempts": self.attempts,
            "tool_steps": self.tool_steps,
            "failure_category": self.failure_category,
            "event_count": len(self.events),
            "last_event": self.events[-1].message if self.events else None,
        }

