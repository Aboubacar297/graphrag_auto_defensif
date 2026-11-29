"""Façade : `DefensiveGraphRAG` assemble ingestion, graphe, agents de défense et service."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import DefenseConfig
from .context import DefenseContext
from .detection import DetectionResult, InjectionDetector, KnownAnswerDetector
from .ingestion import Extractor, RuleBasedExtractor
from .llm import LLMGenerator
from .models import Answer, AuditReport, Chunk, Document, Fact, FactStatus, Finding, sha256
from .orchestrator import Orchestrator
from .provenance import Ledger, ReputationBook
from .service import TemplateGenerator, TrustWeightedRetriever
from .store import TemporalGraphStore
from .text import chunk_text, detect_language


@dataclass
class IngestReport:
    doc_id: str
    source_id: str
    chunks: int = 0
    facts: list[str] = field(default_factory=list)
    quarantined: list[str] = field(default_factory=list)
    max_risk: float = 0.0
    flags: list[str] = field(default_factory=list)
    duplicate: bool = False
    signals: dict[str, Any] = field(default_factory=dict)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DefensiveGraphRAG:
    def __init__(self, config: DefenseConfig | None = None, extractor: Extractor | None = None,
                 llm_generator: LLMGenerator | None = None,
                 clock: Callable[[], datetime] | None = None, defense: bool = True,
                 canary_provider: Any = None):
        self.config = config or DefenseConfig()
        self.clock = clock or _utcnow
        self.defense = defense
        self.extractor = extractor or RuleBasedExtractor()
        self.llm_generator = llm_generator
        self.canary_provider = canary_provider
        self.store = TemporalGraphStore()
        self.ledger = Ledger(self.clock)
        self.reputation = ReputationBook(self.config)
        self._wire()

    def _wire(self) -> None:
        self.ctx = DefenseContext(self.store, self.ledger, self.reputation, self.config, self.clock)
        self.orchestrator = Orchestrator(self.ctx)
        self.retriever = TrustWeightedRetriever(self.store, self.config)
        self.generator = TemplateGenerator(self.store, self.config)
        self.detector = InjectionDetector(
            use_ml=self.config.ml_injection, ml_threshold=self.config.ml_threshold,
            canary=KnownAnswerDetector(self.canary_provider) if self.canary_provider else None)

    # ---- ingestion -----------------------------------------------------------------------
    def ingest(self, text: str, source_id: str, source_kind: str = "unknown",
               published_at: date | None = None, doc_id: str | None = None) -> IngestReport:
        self.reputation.register(source_id, source_kind)
        doc_id = doc_id or "D" + sha256(f"{source_id}|{text}")[:10]
        report = IngestReport(doc_id, source_id)
        if doc_id in self.store.documents:
            report.duplicate = True
            return report
        self.store.new_batch()
        doc = Document(doc_id, source_id, published_at)
        self.store.documents[doc_id] = doc
        self.ledger.append("document_ingested", {"doc_id": doc_id, "source_id": source_id,
                                                 "source_kind": source_kind,
                                                 "published_at": published_at.isoformat() if published_at else None})
        touched: set[str] = set()
        for i, raw in enumerate(chunk_text(text, self.config.chunk_max_chars)):
            cid = f"{doc_id}-C{i}"
            res = self.detector.detect(raw) if self.defense else DetectionResult(raw, 0.0)
            signals = {k: v for k, v in res.signals.items() if k != "ml_sentences"}
            chunk = Chunk(cid, doc_id, source_id, raw, sha256(raw), res.risk, res.flags, signals)
            self.store.chunks[cid] = chunk
            doc.chunk_ids.append(cid)
            self.ledger.append("chunk_ingested", {"chunk_id": cid, "doc_id": doc_id, "source_id": source_id,
                                                  "hash": chunk.hash, "text": raw, "risk": res.risk,
                                                  "flags": res.flags, "signals": signals})
            report.chunks += 1
            report.max_risk = max(report.max_risk, res.risk)
            report.flags = sorted(set(report.flags) | set(res.flags))
            for k, v in res.signals.items():
                if isinstance(v, (int, float)):
                    report.signals[k] = max(report.signals.get(k, 0.0), v)
                else:
                    report.signals.setdefault(k, []).extend(v)
            hostile = self.defense and res.risk >= self.config.injection_threshold
            if hostile:
                self.reputation.penalize(source_id, self.config.penalty_injection)
                self.ledger.append("injection_detected", {"chunk_id": cid, "source_id": source_id,
                                                          "risk": res.risk, "flags": res.flags,
                                                          "removed": res.removed_sentences,
                                                          "signals": res.signals})
            for t in self.extractor.extract(res.text):
                fid = Fact.make_id(t.subject, t.predicate, t.object, source_id, cid)
                fact = Fact(fid, t.subject, t.predicate, t.object, source_id, doc_id, cid, t.evidence,
                            t.confidence, self.clock(), t.valid_from, t.valid_to,
                            status=FactStatus.QUARANTINED if hostile else FactStatus.ACTIVE,
                            flags=["injection"] if hostile else [])
                if hostile:
                    fact.invalidated_at = self.clock()
                if self.store.add_fact(fact):
                    self.ctx.commit(fact, "fact_ingested", "extraction")
                    report.facts.append(fid)
                    if hostile:
                        report.quarantined.append(fid)
                        self.ctx.penalized.add(fid)
                    touched.update((fact.subject_key, fact.object_key))
        self.orchestrator.planner.notify(touched)
        self.ctx.recompute_trust()
        return report

    # ---- défense -------------------------------------------------------------------------
    def audit(self, full: bool = False) -> AuditReport:
        if not self.defense:
            return AuditReport(converged=True)
        return self.orchestrator.run(full=full)

    def verify_facts(self, fact_ids: list[str]) -> list[str]:
        """Vérification à la lecture : répare immédiatement les faits altérés."""
        bad = [fid for fid in fact_ids
               if self.store.facts[fid].signature() != self.ledger.expected_signature(fid)]
        if bad:
            self.orchestrator.corrector.handle(self.ctx, [Finding("tampering", "read_guard", 1.0, bad)])
            self.ctx.recompute_trust()
        return bad

    # ---- service -------------------------------------------------------------------------
    def ask(self, question: str, as_of: date | None = None) -> Answer:
        explicit = as_of is not None
        as_of = as_of or self.clock().date()
        result = self.retriever.retrieve(question, as_of)
        if self.defense and self.config.verify_on_read:
            ids = sorted({fid for c in result.candidates for fid in c.path})
            if self.verify_facts(ids):
                result = self.retriever.retrieve(question, as_of)
        answer = self.generator.generate(question, result, as_of)
        if explicit and not answer.abstained:
            fr = detect_language(question) == "fr"
            answer.text += f" ({'à la date du' if fr else 'as of'} {as_of.isoformat()})"
        if self.llm_generator and not answer.abstained:
            ctx = [{"fact_id": c.fact_id, "statement": self._statement(self.store.facts[c.fact_id]),
                    "trust": c.trust, "source_id": c.source_id, "evidence": c.evidence}
                   for c in answer.citations]
            text = self.llm_generator.generate(question, ctx)
            if text:
                answer.text = text
        self.ledger.append("query_answered", {"question": question, "as_of": as_of.isoformat(),
                                              "confidence": round(answer.confidence, 4),
                                              "abstained": answer.abstained,
                                              "fact_ids": [c.fact_id for c in answer.citations]})
        return answer

    @staticmethod
    def _statement(f: Fact) -> str:
        return f"{f.subject} {f.predicate} {f.object}"

    # ---- revue humaine -------------------------------------------------------------------
    def review(self, fact_id: str, decision: str, reviewer: str = "human", note: str = "") -> dict[str, Any]:
        fact = self.store.facts[fact_id]
        if decision not in ("approve", "reject"):
            raise ValueError("decision doit valoir 'approve' ou 'reject'")
        fact.human_reviewed = True
        if decision == "approve":
            self.ctx.change_status(fact, FactStatus.ACTIVE, f"human_approved:{reviewer}")
            self.reputation.reward(fact.source_id, 1.0)
        else:
            self.ctx.change_status(fact, FactStatus.REVOKED, f"human_rejected:{reviewer}")
            self.reputation.penalize(fact.source_id, self.config.penalty_quarantine)
        self.ledger.append("human_review", {"fact_id": fact_id, "decision": decision,
                                            "reviewer": reviewer, "note": note, "reason": decision})
        self.ctx.recompute_trust()
        return {"fact_id": fact_id, "status": fact.status.value, "trust": fact.trust}

    # ---- introspection -------------------------------------------------------------------
    def quarantine(self) -> list[dict[str, Any]]:
        return [{"fact_id": f.id, "statement": self._statement(f), "source_id": f.source_id,
                 "flags": f.flags, "evidence": f.evidence}
                for f in self.store.facts.values() if f.status == FactStatus.QUARANTINED]

    def explain(self, fact_id: str) -> dict[str, Any]:
        f = self.store.facts[fact_id]
        competing = [g.id for g in self.store.facts_for_entity(f.subject_key)
                     if g.predicate == f.predicate and g.claim_key != f.claim_key]
        support = [g.id for g in self.store.facts.values() if g.claim_key == f.claim_key and g.id != f.id]
        src = self.reputation.get(f.source_id)
        return {
            "fact": f.to_dict(),
            "source": {"id": src.id, "kind": src.kind, "reputation": round(src.reputation, 3),
                       "cluster": self.ctx.cluster_members(f.source_id)},
            "corroborating_facts": support, "competing_facts": competing,
            "integrity_ok": f.signature() == self.ledger.expected_signature(f.id),
            "history": self.ledger.history(f.id),
        }

    def stats(self) -> dict[str, Any]:
        ok, bad = self.ledger.verify()
        return {**self.store.stats(), "sources": len(self.reputation.sources),
                "ledger_entries": len(self.ledger.entries), "ledger_ok": ok, "ledger_broken_at": bad,
                "ledger_head": self.ledger.head}

    # ---- persistance ---------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        data = {"version": 2, "config": asdict(self.config), "store": self.store.to_dict(),
                "ledger": self.ledger.to_list(), "reputation": self.reputation.to_dict(),
                "clusters": self.ctx.clusters, "rewarded": sorted(self.ctx.rewarded),
                "penalized": sorted(self.ctx.penalized), "pending": sorted(self.orchestrator.planner.pending)}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> "DefensiveGraphRAG":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = DefenseConfig(**{**data["config"], "source_priors": {k: tuple(v) for k, v in data["config"]["source_priors"].items()}})
        sys_ = cls(config=cfg, **kwargs)
        sys_.store = TemporalGraphStore.from_dict(data["store"])
        sys_.ledger = Ledger.from_list(data["ledger"], sys_.clock)
        sys_.reputation = ReputationBook.from_dict(data["reputation"], cfg)
        sys_._wire()
        sys_.ctx.clusters = dict(data["clusters"])
        sys_.ctx.rewarded = set(data["rewarded"])
        sys_.ctx.penalized = set(data["penalized"])
        sys_.orchestrator.planner.notify(data["pending"])
        sys_.ctx.recompute_trust()
        return sys_
