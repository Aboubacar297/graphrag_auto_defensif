"""Provenance : registre d'audit chaîné (inviolable) et réputation bayésienne des sources."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

from .config import DefenseConfig
from .models import sha256

GENESIS = "0" * 64


class Ledger:
    """Journal append-only, chaque entrée contient le hash de la précédente.

    Toute modification a posteriori d'une entrée casse la chaîne et est détectée par verify().
    Le registre garde aussi, par fait, la dernière signature légitime et l'instantané associé,
    ce qui permet de détecter les altérations directes du graphe et de les réparer.
    """

    def __init__(self, clock: Callable[[], datetime]):
        self.clock = clock
        self.entries: list[dict[str, Any]] = []
        self._fact_snapshots: dict[str, dict[str, Any]] = {}
        self._chunk_hashes: dict[str, str] = {}

    @property
    def head(self) -> str:
        return self.entries[-1]["hash"] if self.entries else GENESIS

    @staticmethod
    def _entry_hash(entry: dict[str, Any]) -> str:
        body = {k: entry[k] for k in ("index", "ts", "kind", "payload", "prev")}
        return sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, default=str))

    def append(self, kind: str, payload: dict[str, Any]) -> str:
        entry = {"index": len(self.entries), "ts": self.clock().isoformat(), "kind": kind,
                 "payload": payload, "prev": self.head}
        entry["hash"] = self._entry_hash(entry)
        self.entries.append(entry)
        self._index(entry)
        return entry["hash"]

    def _index(self, entry: dict[str, Any]) -> None:
        p = entry["payload"]
        if "fact_snapshot" in p:
            self._fact_snapshots[p["fact_snapshot"]["id"]] = p["fact_snapshot"]
        if entry["kind"] == "chunk_ingested":
            self._chunk_hashes[p["chunk_id"]] = p["hash"]

    def record_fact(self, kind: str, fact, **extra: Any) -> str:
        snap = fact.signed_fields()
        snap["signature"] = fact.signature()
        return self.append(kind, {"fact_snapshot": snap, **extra})

    def expected_signature(self, fact_id: str) -> str | None:
        snap = self._fact_snapshots.get(fact_id)
        return snap["signature"] if snap else None

    def snapshot(self, fact_id: str) -> dict[str, Any] | None:
        return self._fact_snapshots.get(fact_id)

    def chunk_hash(self, chunk_id: str) -> str | None:
        return self._chunk_hashes.get(chunk_id)

    def verify(self) -> tuple[bool, int | None]:
        prev = GENESIS
        for i, e in enumerate(self.entries):
            if e["prev"] != prev or self._entry_hash(e) != e["hash"]:
                return False, i
            prev = e["hash"]
        return True, None

    def history(self, fact_id: str) -> list[dict[str, Any]]:
        out = []
        for e in self.entries:
            p = e["payload"]
            if p.get("fact_snapshot", {}).get("id") == fact_id or p.get("fact_id") == fact_id \
                    or fact_id in p.get("fact_ids", []):
                out.append({"index": e["index"], "ts": e["ts"], "kind": e["kind"],
                            "reason": p.get("reason")})
        return out

    def to_list(self) -> list[dict[str, Any]]:
        return list(self.entries)

    @classmethod
    def from_list(cls, entries: list[dict[str, Any]], clock: Callable[[], datetime]) -> "Ledger":
        led = cls(clock)
        led.entries = list(entries)
        for e in led.entries:
            led._index(e)
        return led


@dataclass
class SourceRecord:
    id: str
    kind: str
    alpha: float
    beta: float

    @property
    def reputation(self) -> float:
        return self.alpha / (self.alpha + self.beta)


class ReputationBook:
    """Réputation Beta(alpha, beta) : moyenne = alpha / (alpha + beta).

    Les sources gagnent en crédit quand leurs faits sont corroborés par des sources
    indépendantes, et en perdent quand leurs faits sont mis en quarantaine.
    """

    def __init__(self, config: DefenseConfig):
        self.config = config
        self.sources: dict[str, SourceRecord] = {}

    def register(self, source_id: str, kind: str = "unknown") -> SourceRecord:
        if source_id not in self.sources:
            kind = kind if kind in self.config.source_priors else "unknown"
            a, b = self.config.source_priors[kind]
            self.sources[source_id] = SourceRecord(source_id, kind, a, b)
        return self.sources[source_id]

    def get(self, source_id: str) -> SourceRecord:
        return self.register(source_id)

    def score(self, source_id: str) -> float:
        return self.get(source_id).reputation

    def reward(self, source_id: str, weight: float) -> None:
        self.get(source_id).alpha += weight

    def penalize(self, source_id: str, weight: float) -> None:
        self.get(source_id).beta += weight

    def to_dict(self) -> dict[str, Any]:
        return {k: vars(v) for k, v in self.sources.items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any], config: DefenseConfig) -> "ReputationBook":
        book = cls(config)
        book.sources = {k: SourceRecord(**v) for k, v in data.items()}
        return book
