"""
Shared types for the benchmark's store layer.

Every backend stores the same chunks and answers the same three questions:
dense similarity, lexical match and a fused hybrid ranking, each under the
same metadata filter. That keeps the backends swappable and comparable.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

# Kinds of knowledge in the corpus. Documentation is timeless enough to
# survive a recency filter; everything else has to be fresh to count.
TIMELESS_KINDS = frozenset({"docs"})


@dataclass
class Chunk:
    id: str
    text: str
    protocol: str
    kind: str              # docs | pool | governance | incident
    observed_at: int       # unix seconds: when the fact was true, not when we stored it
    source: str = ""       # URL or API the fact came from
    status: str = ""       # lifecycle state when it matters, e.g. governance "open" | "closed"
    vector: list[float] | None = None

    def metadata(self) -> dict:
        return {
            "protocol": self.protocol,
            "kind": self.kind,
            "observed_at": self.observed_at,
            "source": self.source,
            "status": self.status,
        }


@dataclass
class Filters:
    """
    protocols: keep chunks about these protocols only (None = any).
    kinds: keep these kinds only (None = any).
    fresh_since: unix seconds; non-timeless chunks older than this are dropped.
    status: keep chunks in this lifecycle state only (None = any).
    """
    protocols: list[str] | None = None
    kinds: list[str] | None = None
    fresh_since: int | None = None
    status: str | None = None
    source: str | None = None      # exact URL for a position's pool

    def keeps(self, meta: dict) -> bool:
        if self.protocols and meta.get("protocol") not in self.protocols:
            return False
        if self.kinds and meta.get("kind") not in self.kinds:
            return False
        if self.source and meta.get("source") != self.source:
            return False
        if self.status and meta.get("status") != self.status:
            return False
        if self.fresh_since and meta.get("kind") not in TIMELESS_KINDS:
            return int(meta.get("observed_at", 0)) >= self.fresh_since
        return True

    @classmethod
    def fresh(cls, days: float, **kw) -> Filters:
        return cls(fresh_since=int(time.time() - days * 86400), **kw)


@dataclass
class Hit:
    id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)

    @property
    def age_hours(self) -> float:
        return (time.time() - int(self.metadata.get("observed_at", 0))) / 3600


def rrf(rankings: list[list[Hit]], k: int = 60, limit: int = 10) -> list[Hit]:
    """Reciprocal rank fusion: rank-based, so dense and lexical scores need no calibration."""
    fused: dict[str, Hit] = {}
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking):
            scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (k + rank + 1)
            fused.setdefault(hit.id, hit)
    ordered = sorted(scores, key=scores.get, reverse=True)[:limit]
    return [Hit(id=i, text=fused[i].text, score=scores[i], metadata=fused[i].metadata) for i in ordered]


class KnowledgeStore(Protocol):
    name: str

    def reset(self) -> None: ...
    def upsert(self, chunks: list[Chunk]) -> None: ...
    def dense(self, vector: list[float], k: int, filters: Filters | None = None) -> list[Hit]: ...
    def lexical(self, text: str, k: int, filters: Filters | None = None) -> list[Hit]: ...
    def hybrid(self, text: str, vector: list[float], k: int, filters: Filters | None = None) -> list[Hit]: ...
    def count(self) -> int: ...
