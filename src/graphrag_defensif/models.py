"""Modèles de données : faits bi-temporels avec provenance, constats, actions, réponses."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Any

from .text import canonical


class FactStatus(str, Enum):
    ACTIVE = "active"            # utilisable
    DISPUTED = "disputed"        # utilisable, mais signalé comme incertain
    QUARANTINED = "quarantined"  # exclu, révisable par un humain
    REVOKED = "revoked"          # rejeté définitivement


USABLE = (FactStatus.ACTIVE, FactStatus.DISPUTED)


def sha256(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _d(v: date | None) -> str | None:
    return v.isoformat() if v else None


@dataclass
class Triple:
    """Sortie brute d'un extracteur (LLM ou règles)."""
    subject: str
    predicate: str
    object: str
    evidence: str
    confidence: float = 0.9
    valid_from: date | None = None
    valid_to: date | None = None


@dataclass
class Chunk:
    id: str
    doc_id: str
    source_id: str
    text: str
    hash: str
    risk: float = 0.0
    flags: list[str] = field(default_factory=list)
    signals: dict[str, Any] = field(default_factory=dict)


@dataclass
class Document:
    id: str
    source_id: str
    published_at: date | None
    chunk_ids: list[str] = field(default_factory=list)


@dataclass
class Fact:
    """Arête du graphe. Bi-temporelle :
    - temps du monde : valid_from / valid_to (quand le fait est vrai)
    - temps système  : recorded_at / invalidated_at (quand le système l'a appris / retiré)
    """
    id: str
    subject: str
    predicate: str
    object: str
    source_id: str
    doc_id: str
    chunk_id: str
    evidence: str
    extraction_confidence: float
    recorded_at: datetime
    valid_from: date | None = None
    valid_to: date | None = None
    invalidated_at: datetime | None = None
    status: FactStatus = FactStatus.ACTIVE
    trust: float = 0.0
    flags: list[str] = field(default_factory=list)
    human_reviewed: bool = False

    @property
    def subject_key(self) -> str:
        return canonical(self.subject)

    @property
    def object_key(self) -> str:
        return canonical(self.object)

    @property
    def claim_key(self) -> tuple[str, str, str]:
        return (self.subject_key, self.predicate, self.object_key)

    def valid_at(self, when: date) -> bool:
        if self.valid_from and when < self.valid_from:
            return False
        if self.valid_to and when >= self.valid_to:
            return False
        return True

    def overlaps(self, other: "Fact") -> bool:
        a0, a1 = self.valid_from or date.min, self.valid_to or date.max
        b0, b1 = other.valid_from or date.min, other.valid_to or date.max
        return a0 < b1 and b0 < a1

    def signed_fields(self) -> dict[str, Any]:
        """Champs couverts par la signature d'intégrité."""
        return {
            "id": self.id, "subject": self.subject, "predicate": self.predicate,
            "object": self.object, "source_id": self.source_id, "doc_id": self.doc_id,
            "chunk_id": self.chunk_id, "evidence": self.evidence,
            "valid_from": _d(self.valid_from), "valid_to": _d(self.valid_to),
            "status": self.status.value,
        }

    def signature(self) -> str:
        return sha256(json.dumps(self.signed_fields(), sort_keys=True, ensure_ascii=False))

    @staticmethod
    def make_id(subject: str, predicate: str, obj: str, source_id: str, chunk_id: str) -> str:
        raw = f"{canonical(subject)}|{predicate}|{canonical(obj)}|{source_id}|{chunk_id}"
        return "F" + sha256(raw)[:12]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        d["recorded_at"] = self.recorded_at.isoformat()
        d["invalidated_at"] = self.invalidated_at.isoformat() if self.invalidated_at else None
        d["valid_from"] = _d(self.valid_from)
        d["valid_to"] = _d(self.valid_to)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Fact":
        d = dict(d)
        d["status"] = FactStatus(d["status"])
        d["recorded_at"] = datetime.fromisoformat(d["recorded_at"])
        d["invalidated_at"] = datetime.fromisoformat(d["invalidated_at"]) if d.get("invalidated_at") else None
        d["valid_from"] = date.fromisoformat(d["valid_from"]) if d.get("valid_from") else None
        d["valid_to"] = date.fromisoformat(d["valid_to"]) if d.get("valid_to") else None
        return cls(**d)


@dataclass
class Finding:
    """Constat émis par un agent de défense."""
    kind: str
    agent: str
    severity: float
    fact_ids: list[str] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)
    entity: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Action:
    """Action correctrice appliquée au graphe (toujours journalisée)."""
    kind: str          # quarantine | dispute | supersede | repair | penalize | reward | cluster | restore
    target: str
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class AuditReport:
    rounds: int = 0
    findings: list[Finding] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    converged: bool = False

    def summary(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        for f in self.findings:
            by_kind[f.kind] = by_kind.get(f.kind, 0) + 1
        by_action: dict[str, int] = {}
        for a in self.actions:
            by_action[a.kind] = by_action.get(a.kind, 0) + 1
        return {"rounds": self.rounds, "converged": self.converged,
                "findings": by_kind, "actions": by_action}


@dataclass
class Citation:
    fact_id: str
    source_id: str
    trust: float
    evidence: str
    status: str


@dataclass
class Answer:
    question: str
    text: str
    confidence: float
    abstained: bool = False
    uncertain: bool = False
    value: str | None = None
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    as_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["confidence"] = round(self.confidence, 3)
        return d
