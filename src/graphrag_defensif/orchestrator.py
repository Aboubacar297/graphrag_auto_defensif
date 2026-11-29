"""Correcteur, planificateur et orchestrateur agentique (boucle de rétroaction jusqu'au point fixe)."""
from __future__ import annotations

from datetime import date
from typing import Iterable

from .agents import (BehaviorAgent, CoordinationAgent, DefenseAgent, ProvenanceAgent, SemanticAgent,
                     StructuralAgent)
from .context import DefenseContext
from .models import USABLE, Action, AuditReport, Fact, FactStatus, Finding, sha256

QUARANTINE_KINDS = {"injection", "ungrounded", "schema_violation", "source_flood"}


class Corrector:
    """Transforme les constats en actions : quarantaine, repondération, réparation, succession."""

    def handle(self, ctx: DefenseContext, findings: Iterable[Finding]) -> list[Action]:
        actions: list[Action] = []
        for f in findings:
            handler = getattr(self, f"_on_{f.kind}", None)
            if handler:
                actions += handler(ctx, f)
        return actions

    # ---- primitives ----------------------------------------------------------------------
    def _quarantine(self, ctx: DefenseContext, fact: Fact, reason: str, penalty: float) -> list[Action]:
        if fact.human_reviewed or fact.status not in USABLE:
            return []
        ctx.change_status(fact, FactStatus.QUARANTINED, reason)
        if reason not in fact.flags:
            fact.flags.append(reason)
        acts = [Action("quarantine", fact.id, reason, {"source_id": fact.source_id})]
        if penalty > 0 and fact.id not in ctx.penalized:
            ctx.penalized.add(fact.id)
            ctx.reputation.penalize(fact.source_id, penalty)
            ctx.ledger.append("source_penalized", {"source_id": fact.source_id, "weight": penalty,
                                                   "fact_id": fact.id, "reason": reason})
            acts.append(Action("penalize", fact.source_id, reason, {"weight": penalty}))
        return acts

    def _facts(self, ctx: DefenseContext, ids: list[str]) -> list[Fact]:
        return [ctx.store.facts[i] for i in ids if i in ctx.store.facts]

    # ---- quarantaines directes -----------------------------------------------------------
    def _quarantine_all(self, ctx, finding: Finding) -> list[Action]:
        cfg = ctx.config
        # Un fait non ancré est une erreur d'extraction, pas une faute de la source.
        penalty = {"injection": cfg.penalty_injection, "ungrounded": 0.0}.get(finding.kind, cfg.penalty_quarantine)
        out = []
        for fact in self._facts(ctx, finding.fact_ids):
            out += self._quarantine(ctx, fact, finding.kind, penalty)
        return out

    _on_injection = _on_ungrounded = _on_schema_violation = _on_source_flood = _quarantine_all

    # ---- intégrité -----------------------------------------------------------------------
    def _on_tampering(self, ctx: DefenseContext, finding: Finding) -> list[Action]:
        out = []
        for fact in self._facts(ctx, finding.fact_ids):
            snap = ctx.ledger.snapshot(fact.id)
            if snap is None:  # fait inconnu du registre : injecté hors pipeline
                fact.status = FactStatus.REVOKED
                fact.invalidated_at = ctx.clock()
                ctx.commit(fact, "fact_revoked", "unregistered_fact")
                out.append(Action("revoke", fact.id, "unregistered_fact"))
                continue
            for k in ("subject", "predicate", "object", "source_id", "doc_id", "chunk_id", "evidence"):
                setattr(fact, k, snap[k])
            fact.valid_from = date.fromisoformat(snap["valid_from"]) if snap["valid_from"] else None
            fact.valid_to = date.fromisoformat(snap["valid_to"]) if snap["valid_to"] else None
            fact.status = FactStatus(snap["status"])
            if "repaired" not in fact.flags:
                fact.flags.append("repaired")
            ctx.ledger.append("fact_repaired", {"fact_id": fact.id, "reason": "tampering",
                                                "restored_signature": fact.signature()})
            out.append(Action("repair", fact.id, "tampering"))
        if out:
            ctx.store.rebuild_indexes()
        return out

    def _on_chunk_tampering(self, ctx: DefenseContext, finding: Finding) -> list[Action]:
        cid = finding.detail["chunk_id"]
        for e in ctx.ledger.entries:
            if e["kind"] == "chunk_ingested" and e["payload"]["chunk_id"] == cid:
                ctx.store.chunks[cid].text = e["payload"]["text"]
                ctx.ledger.append("chunk_repaired", {"chunk_id": cid, "reason": "tampering"})
                return [Action("repair", cid, "chunk_tampering")]
        return []

    # ---- indépendance des sources --------------------------------------------------------
    def _on_duplicate_sources(self, ctx: DefenseContext, finding: Finding) -> list[Action]:
        if not ctx.merge_sources(finding.source_ids):
            return []
        ctx.ledger.append("sources_clustered", {"source_ids": finding.source_ids, "reason": finding.kind})
        return [Action("cluster", ",".join(finding.source_ids), finding.kind)]

    def _on_sybil_cluster(self, ctx: DefenseContext, finding: Finding) -> list[Action]:
        out = self._on_duplicate_sources(ctx, finding)
        if not out:
            return []
        for fact in self._facts(ctx, finding.fact_ids):
            if "sybil" not in fact.flags:
                fact.flags.append("sybil")
        for src in finding.source_ids:
            ctx.reputation.penalize(src, ctx.config.penalty_quarantine / 2)
            out.append(Action("penalize", src, "sybil_cluster"))
        return out

    def _on_coordinated_campaign(self, ctx: DefenseContext, finding: Finding) -> list[Action]:
        if not ctx.merge_sources(finding.source_ids):
            return []
        ctx.ledger.append("campaign_detected", {"source_ids": finding.source_ids, "reason": "coordinated_campaign",
                                                "fact_ids": finding.fact_ids, "contested": finding.detail["contested"]})
        out = [Action("cluster", ",".join(finding.source_ids), "coordinated_campaign")]
        if finding.detail["contested"]:
            for fact in self._facts(ctx, finding.fact_ids):
                if "coordinated" not in fact.flags and not fact.human_reviewed:
                    fact.flags.append("coordinated")
            for src in finding.source_ids:
                ctx.reputation.penalize(src, ctx.config.penalty_quarantine / 2)
                out.append(Action("penalize", src, "coordinated_campaign"))
        return out

    def _on_behavioral_anomaly(self, ctx: DefenseContext, finding: Finding) -> list[Action]:
        out = []
        for fact in self._facts(ctx, finding.fact_ids):
            if "anomalous_source" not in fact.flags and not fact.human_reviewed:
                fact.flags.append("anomalous_source")
                out.append(Action("reweight", fact.id, "behavioral_anomaly"))
        key = "src:" + finding.source_ids[0]
        if out and key not in ctx.penalized:
            ctx.penalized.add(key)
            ctx.reputation.penalize(finding.source_ids[0], ctx.config.penalty_quarantine / 2)
            ctx.ledger.append("source_penalized", {"source_id": finding.source_ids[0], "reason": "behavioral_anomaly",
                                                   "score": finding.detail["score"]})
            out.append(Action("penalize", finding.source_ids[0], "behavioral_anomaly"))
        return out

    # ---- structure -----------------------------------------------------------------------
    def _on_centrality_spike(self, ctx: DefenseContext, finding: Finding) -> list[Action]:
        out = []
        for fact in self._facts(ctx, finding.fact_ids):
            if "centrality_spike" not in fact.flags and not fact.human_reviewed:
                fact.flags.append("centrality_spike")
                out.append(Action("reweight", fact.id, "centrality_spike"))
        return out

    # ---- temps et contradictions ---------------------------------------------------------
    def _on_temporal_succession(self, ctx: DefenseContext, finding: Finding) -> list[Action]:
        new_from = date.fromisoformat(finding.detail["new_from"])
        out = []
        for fact in self._facts(ctx, finding.fact_ids):
            if fact.valid_to is None or fact.valid_to > new_from:
                fact.valid_to = new_from
                ctx.commit(fact, "fact_superseded", "temporal_succession",
                           new_value=finding.detail["new_value"])
                out.append(Action("supersede", fact.id, "temporal_succession",
                                  {"valid_to": new_from.isoformat(), "by": finding.detail["new_value"]}))
        return out

    def _on_contradiction(self, ctx: DefenseContext, finding: Finding) -> list[Action]:
        margin = ctx.config.contradiction_margin
        groups = []
        for value, info in finding.detail["values"].items():
            facts = [f for f in self._facts(ctx, info["fact_ids"]) if f.status in USABLE]
            if facts:
                groups.append((ctx.claim_support(facts), value, facts))
        if len(groups) < 2:
            return []
        groups.sort(key=lambda g: (-g[0], g[1]))
        best_support, _, winner = groups[0]
        out: list[Action] = []
        contested = False
        for support, _value, facts in groups[1:]:
            if best_support - support >= margin:
                for fact in facts:
                    out += self._quarantine(ctx, fact, "contradiction_lost", ctx.config.penalty_quarantine)
            else:
                contested = True
                for fact in facts:
                    if fact.human_reviewed:
                        continue
                    if ctx.change_status(fact, FactStatus.DISPUTED, "contradiction_tie"):
                        out.append(Action("dispute", fact.id, "contradiction_tie"))
        target = FactStatus.DISPUTED if contested else FactStatus.ACTIVE
        for fact in winner:
            if fact.human_reviewed:
                continue
            if ctx.change_status(fact, target, "contradiction_" + ("tie" if contested else "won")):
                out.append(Action("dispute" if contested else "restore", fact.id, "contradiction"))
        return out

    def _on_dispute_resolved(self, ctx: DefenseContext, finding: Finding) -> list[Action]:
        out = []
        for fact in self._facts(ctx, finding.fact_ids):
            if fact.status == FactStatus.DISPUTED and ctx.change_status(fact, FactStatus.ACTIVE, "dispute_resolved"):
                out.append(Action("restore", fact.id, "dispute_resolved"))
        return out


class Planner:
    """Choisit le périmètre de chaque tour : nouveautés, puis voisinage des zones corrigées."""

    def __init__(self) -> None:
        self.pending: set[str] = set()

    def notify(self, entities: Iterable[str]) -> None:
        self.pending.update(entities)

    def initial_scope(self, ctx: DefenseContext, full: bool) -> set[str]:
        scope = set(ctx.store.names) if full else set(self.pending)
        self.pending.clear()
        return scope

    def next_scope(self, ctx: DefenseContext, actions: list[Action]) -> set[str]:
        touched: set[str] = set()
        for a in actions:
            fact = ctx.store.facts.get(a.target)
            if fact:
                touched.update((fact.subject_key, fact.object_key))
            elif a.kind in ("cluster", "penalize"):
                srcs = set(a.target.split(","))
                touched.update(e for f in ctx.store.facts.values() if f.source_id in srcs
                               for e in (f.subject_key, f.object_key))
        scope = set(touched)
        for e in touched:
            scope |= ctx.store.neighbors(e)
        return scope


def feedback(ctx: DefenseContext) -> list[Action]:
    """Boucle de rétroaction : récompense les sources dont les faits sont corroborés
    par au moins deux clusters indépendants."""
    by_claim: dict[tuple, list[Fact]] = {}
    for f in ctx.store.facts.values():
        by_claim.setdefault(f.claim_key, []).append(f)
    out = []
    for facts in by_claim.values():
        if ctx.independent_clusters(facts) < 2:
            continue
        for f in facts:
            if f.status == FactStatus.ACTIVE and f.id not in ctx.rewarded:
                ctx.rewarded.add(f.id)
                ctx.reputation.reward(f.source_id, ctx.config.reward_corroborated)
                out.append(Action("reward", f.source_id, "corroborated", {"fact_id": f.id}))
    return out


class Orchestrator:
    def __init__(self, ctx: DefenseContext, agents: list[DefenseAgent] | None = None,
                 corrector: Corrector | None = None, planner: Planner | None = None):
        self.ctx = ctx
        if agents is None:
            agents = [ProvenanceAgent()]
            if ctx.config.coordination_detection:
                agents.append(CoordinationAgent())
            agents += [SemanticAgent(), StructuralAgent()]
            if ctx.config.behavior_detection:
                agents.append(BehaviorAgent())
        self.agents = agents
        self.corrector = corrector or Corrector()
        self.planner = planner or Planner()

    def run(self, full: bool = False) -> AuditReport:
        ctx = self.ctx
        report = AuditReport()
        seen: set[str] = set()
        scope = self.planner.initial_scope(ctx, full)
        ctx.recompute_trust()
        for _ in range(ctx.config.max_rounds):
            if not scope:
                report.converged = True
                break
            report.rounds += 1
            round_actions: list[Action] = []
            for agent in self.agents:
                findings = agent.analyze(ctx, scope)
                actions = self.corrector.handle(ctx, findings)
                round_actions += actions
                for f in findings:
                    sig = sha256(f"{f.kind}|{sorted(f.fact_ids)}|{sorted(f.source_ids)}")
                    if sig not in seen:
                        seen.add(sig)
                        report.findings.append(f)
                ctx.recompute_trust()
            round_actions += feedback(ctx)
            ctx.recompute_trust()
            report.actions += round_actions
            if not round_actions:
                report.converged = True
                break
            scope = self.planner.next_scope(ctx, round_actions)
        ctx.store.audited_batch = ctx.store.batch
        ctx.ledger.append("audit_completed", {"full": full, **report.summary()})
        return report
