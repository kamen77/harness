"""Structured memory store."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


MEMORY_SCOPES = {"task", "file", "session"}


@dataclass(frozen=True)
class MemoryRecord:
    scope: str
    text: str
    tags: tuple[str, ...] = ()
    source: str | None = None
    checksum: str | None = None
    importance: float = 1.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    id: str = ""

    def with_id(self) -> "MemoryRecord":
        if self.id:
            return self
        payload = json.dumps(
            {
                "scope": self.scope,
                "text": self.text,
                "tags": self.tags,
                "source": self.source,
                "checksum": self.checksum,
            },
            sort_keys=True,
        )
        return MemoryRecord(
            scope=self.scope,
            text=self.text,
            tags=self.tags,
            source=self.source,
            checksum=self.checksum,
            importance=self.importance,
            created_at=self.created_at,
            updated_at=self.updated_at,
            id=hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16],
        )


class MemoryStore:
    """JSONL-backed memory with relevance and freshness scoring."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.records: list[MemoryRecord] = []
        if path and path.exists():
            self.records = [self._from_dict(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    @staticmethod
    def _from_dict(data: dict) -> MemoryRecord:
        return MemoryRecord(
            scope=data["scope"],
            text=data["text"],
            tags=tuple(data.get("tags", ())),
            source=data.get("source"),
            checksum=data.get("checksum"),
            importance=float(data.get("importance", 1.0)),
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
            id=data.get("id", ""),
        ).with_id()

    def add(
        self,
        text: str,
        *,
        scope: str = "session",
        tags: Iterable[str] = (),
        source: str | None = None,
        importance: float = 1.0,
        checksum: str | None = None,
    ) -> MemoryRecord:
        if scope not in MEMORY_SCOPES:
            raise ValueError(f"Unknown memory scope: {scope}")
        record = MemoryRecord(
            scope=scope,
            text=text,
            tags=tuple(tags),
            source=source,
            checksum=checksum,
            importance=importance,
        ).with_id()
        self.records = [existing for existing in self.records if existing.id != record.id]
        self.records.append(record)
        self.save()
        return record

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(asdict(record), ensure_ascii=False, sort_keys=True) for record in self.records]
        self.path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def recall(self, query: str, *, limit: int = 5, now: float | None = None) -> list[MemoryRecord]:
        now = now or time.time()
        scored = [(self._score(record, query, now), record) for record in self.records]
        scored = [(score, record) for score, record in scored if score > 0]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [record for _, record in scored[:limit]]

    def freshness(self, record: MemoryRecord, workspace_root: Path | None = None) -> str:
        if not record.source or not record.checksum:
            return "unknown"
        source = Path(record.source)
        if not source.is_absolute() and workspace_root:
            source = workspace_root / source
        if not source.exists():
            return "missing"
        return "fresh" if file_checksum(source) == record.checksum else "stale"

    @staticmethod
    def _score(record: MemoryRecord, query: str, now: float) -> float:
        query_terms = _terms(query)
        record_terms = _terms(record.text) | {tag.lower() for tag in record.tags}
        if not query_terms:
            return record.importance
        overlap = len(query_terms & record_terms)
        tag_overlap = len(query_terms & {tag.lower() for tag in record.tags})
        age_days = max(0.0, (now - record.updated_at) / 86400)
        freshness = math.exp(-age_days / 30)
        return (overlap + 0.75 * tag_overlap) * record.importance * (0.5 + freshness)


def _terms(text: str) -> set[str]:
    return {term.lower() for term in re.findall(r"[A-Za-z0-9_\-]{2,}", text)}


def file_checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

