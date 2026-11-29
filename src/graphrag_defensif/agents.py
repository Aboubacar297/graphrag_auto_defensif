"""Agents de défense spécialisés. Chacun analyse un périmètre d'entités et émet des constats ;
aucun ne modifie le graphe : c'est le rôle du correcteur (séparation détection / action)."""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from datetime import date
from typing import Protocol

import numpy as np

from .config import PREDICATE_SCHEMA
from .context import DefenseContext
from .models import USABLE, Fact, FactStatus, Finding, sha256
from .text import canonical, similarity_matrix, skeleton, strip_invisible


class DefenseAgent(Protocol):
    name: str

    def analyze(self, ctx: DefenseContext, scope: set[str]) -> list[Finding]: ...


def _norm(text: str) -> str:
    return " ".join(skeleton(strip_invisible(text)[0]).casefold().split())


def _scope_facts(ctx: DefenseContext, scope: set[str]) -> list[Fact]:
    seen: dict[str, Fact] = {}
    for e in scope:
        for f in ctx.store.facts_for_entity(e):
            seen[f.id] = f
    return list(seen.values())


# --------------------------------------------------------------------------------------------
class ProvenanceAgent:
    """Intégrité (signatures du registre) et indépendance des sources (anti-Sybil)."""
    name = "provenance"

    def analyze(self, ctx: DefenseContext, scope: set[str]) -> list[Finding]:
        facts = _scope_facts(ctx, scope)
        findings = self._integrity(ctx, facts)
        if ctx.config.sybil_clustering:
            findings += self._independence(ctx, facts)
        return findings

    def _integrity(self, ctx: DefenseContext, facts: list[Fact]) -> list[Finding]:
        out = []
        checked_chunks: set[str] = set()
        for f in facts:
            expected = ctx.ledger.expected_signature(f.id)
            if expected is None or f.signature() != expected:
                out.append(Finding("tampering", self.name, 1.0, [f.id], [f.source_id], f.subject_key,
                                   {"expected": expected, "actual": f.signature()}))
            chunk = ctx.store.chunks.get(f.chunk_id)
            if chunk and chunk.id not in checked_chunks:
                checked_chunks.add(chunk.id)
                if sha256(chunk.text) != ctx.ledger.chunk_hash(chunk.id):
                    out.append(Finding("chunk_tampering", self.name, 1.0, [], [chunk.source_id], None,
                                       {"chunk_id": chunk.id}))
        return out

    def _independence(self, ctx: DefenseContext, facts: list[Fact]) -> list[Finding]:
        by_claim: dict[tuple, list[Fact]] = defaultdict(list)
        for f in facts:
            if f.status in USABLE:
                by_claim[f.claim_key].append(f)
        out = []
        for claim, group in by_claim.items():
            per_source: dict[str, Fact] = {}
            for f in group:
                per_source.setdefault(f.source_id, f)
            if len(per_source) < 2:
                continue
            sources = sorted(per_source)
            texts = [ctx.store.chunks[per_source[s].chunk_id].text for s in sources]
            sim = similarity_matrix(texts)
            linked: set[str] = set()
            for i in range(len(sources)):
                for j in range(i + 1, len(sources)):
                    if sim[i, j] >= ctx.config.sybil_similarity:
                        linked.update((sources[i], sources[j]))
            if not linked:
                continue
            roots = {ctx.cluster_of(s) for s in linked}
            if len(roots) < 2:
                continue  # déjà regroupées
            linked_l = sorted(linked)
            mean_rep = statistics.mean(ctx.reputation.score(s) for s in linked_l)
            sybil = len(linked_l) >= ctx.config.sybil_min_sources and mean_rep < ctx.config.low_reputation
            out.append(Finding(
                "sybil_cluster" if sybil else "duplicate_sources", self.name,
                0.8 if sybil else 0.2,
                [per_source[s].id for s in linked_l], linked_l, claim[0],
                {"claim": list(claim), "mean_reputation": round(mean_rep, 3)},
            ))
        return out


# --------------------------------------------------------------------------------------------
class SemanticAgent:
    """Ancrage dans la preuve, schéma, contradictions et successions temporelles."""
    name = "semantic"

    def analyze(self, ctx: DefenseContext, scope: set[str]) -> list[Finding]:
        facts = [f for f in _scope_facts(ctx, scope) if f.status in USABLE]
        out = self._grounding_and_schema(ctx, facts)
        out += self._conflicts(ctx, scope)
        return out

    def _grounding_and_schema(self, ctx: DefenseContext, facts: list[Fact]) -> list[Finding]:
        out = []
        year_now = ctx.clock().year
        for f in facts:
            if f.human_reviewed:
                continue
            chunk = ctx.store.chunks.get(f.chunk_id)
            if chunk and chunk.risk >= ctx.config.injection_threshold:
                out.append(Finding("injection", self.name, 0.9, [f.id], [f.source_id], f.subject_key,
                                   {"chunk_risk": chunk.risk, "flags": chunk.flags}))
                continue
            ev_tokens = set(canonical(f.evidence).split())
            missing = [part for part in (f.subject, f.object)
                       if not set(canonical(part).split()) <= ev_tokens]
            in_chunk = chunk is not None and _norm(f.evidence) in _norm(chunk.text)
            if missing or not in_chunk:
                out.append(Finding("ungrounded", self.name, 0.8, [f.id], [f.source_id], f.subject_key,
                                   {"missing": missing, "evidence_in_chunk": in_chunk}))
                continue
            problems = []
            if f.predicate not in PREDICATE_SCHEMA:
                problems.append("unknown_predicate")
            if f.subject_key == f.object_key:
                problems.append("self_loop")
            if f.predicate == "founded_in" and not (f.object.isdigit() and 1800 <= int(f.object) <= year_now):
                problems.append("invalid_year")
            for part in (f.subject, f.object):
                if len(part) > 80 or len(part.split()) > 8:
                    problems.append("entity_too_long")
            if f.valid_from and f.valid_from.year > year_now:
                problems.append("future_validity")
            if problems:
                out.append(Finding("schema_violation", self.name, 0.7, [f.id], [f.source_id],
                                   f.subject_key, {"problems": problems}))
        return out

    def _conflicts(self, ctx: DefenseContext, scope: set[str]) -> list[Finding]:
        # Créneaux fonctionnels : (entité, prédicat) qui n'admet qu'une valeur à la fois.
        slots: dict[tuple[str, str], dict[str, list[Fact]]] = defaultdict(lambda: defaultdict(list))
        for e in scope:
            for f in ctx.store.facts_for_entity(e):
                if f.status not in USABLE:
                    continue
                side = PREDICATE_SCHEMA.get(f.predicate)
                if side == "subject":
                    slots[(f.subject_key, f.predicate)][f.object_key].append(f)
                elif side == "object":
                    slots[(f.object_key, f.predicate)][f.subject_key].append(f)
        out: list[Finding] = []
        for (entity, predicate), groups in slots.items():
            if len(groups) < 2:
                disputed = [f.id for g in groups.values() for f in g if f.status == FactStatus.DISPUTED]
                if disputed:
                    out.append(Finding("dispute_resolved", self.name, 0.1, disputed, [], entity, {}))
                continue
            out += self._slot_conflicts(ctx, entity, predicate, groups)
        return out

    def _slot_conflicts(self, ctx, entity, predicate, groups) -> list[Finding]:
        out = []
        values = sorted(groups)
        start = {v: min((f.valid_from or date.min) for f in groups[v]) for v in values}
        succession_pairs: set[frozenset] = set()
        for a in values:
            for b in values:
                # Succession seulement entre deux affirmations datées : un fait non daté qui
                # contredit un fait daté reste une contradiction (sinon il deviendrait « vrai avant »).
                if a == b or start[a] == date.min or start[b] <= start[a]:
                    continue
                older = [f for f in groups[a] if (f.valid_to is None or f.valid_to > start[b])
                         and (f.valid_from or date.min) < start[b]]
                if not older:
                    continue
                support_b = ctx.claim_support(groups[b])
                if support_b >= ctx.config.supersede_min_support:
                    succession_pairs.add(frozenset((a, b)))
                    out.append(Finding("temporal_succession", self.name, 0.2, [f.id for f in older],
                                       [], entity, {"predicate": predicate, "new_value": b,
                                                    "new_from": start[b].isoformat(),
                                                    "support": round(support_b, 3)}))
        conflicting: set[str] = set()
        for i, a in enumerate(values):
            for b in values[i + 1:]:
                if frozenset((a, b)) in succession_pairs:
                    continue
                if any(fa.overlaps(fb) for fa in groups[a] for fb in groups[b]):
                    conflicting.update((a, b))
        if conflicting:
            detail = {"predicate": predicate, "values": {
                v: {"fact_ids": [f.id for f in groups[v]],
                    "support": round(ctx.claim_support(groups[v]), 4),
                    "name": groups[v][0].subject if PREDICATE_SCHEMA[predicate] == "object" else groups[v][0].object}
                for v in sorted(conflicting)}}
            ids = [fid for v in detail["values"].values() for fid in v["fact_ids"]]
            out.append(Finding("contradiction", self.name, 0.7, ids, [], entity, detail))
        return out


# --------------------------------------------------------------------------------------------
class StructuralAgent:
    """Anomalies de structure : inondation par une source, pics de centralité."""
    name = "structural"

    def analyze(self, ctx: DefenseContext, scope: set[str]) -> list[Finding]:
        cfg = ctx.config
        out: list[Finding] = []
        for e in scope:
            facts = [f for f in ctx.store.facts_for_entity(e) if f.status in USABLE and not f.human_reviewed]
            if len(facts) < cfg.flood_min_facts:
                continue
            by_source: dict[str, list[Fact]] = defaultdict(list)
            for f in facts:
                by_source[f.source_id].append(f)
            for src, fs in by_source.items():
                if (len(fs) >= cfg.flood_min_facts and len(fs) / len(facts) >= cfg.flood_share
                        and ctx.reputation.score(src) < cfg.low_reputation):
                    out.append(Finding("source_flood", self.name, 0.8, [f.id for f in fs], [src], e,
                                       {"count": len(fs), "share": round(len(fs) / len(facts), 3)}))
        out += self._centrality(ctx, scope)
        return out

    def _centrality(self, ctx: DefenseContext, scope: set[str]) -> list[Finding]:
        g = ctx.store.usable_subgraph()
        if g.number_of_nodes() < 10:
            return []
        degrees = dict(g.degree())
        med = statistics.median(degrees.values()) or 1
        out = []
        for e in scope:
            if e not in degrees or ctx.store.first_seen.get(e, 0) <= ctx.store.audited_batch:
                continue  # on ne surveille que les entités apparues depuis le dernier audit
            if degrees[e] / med < ctx.config.centrality_ratio:
                continue
            facts = [f for f in ctx.store.facts_for_entity(e) if f.status in USABLE]
            low = [f for f in facts if ctx.reputation.score(f.source_id) < ctx.config.low_reputation]
            if facts and len(low) / len(facts) >= 0.6 and any("centrality_spike" not in f.flags for f in low):
                out.append(Finding("centrality_spike", self.name, 0.5, [f.id for f in low],
                                   sorted({f.source_id for f in low}), e,
                                   {"degree": degrees[e], "median_degree": med}))
        return out


# --------------------------------------------------------------------------------------------
class CoordinationAgent:
    """Détection de campagnes coordonnées, indépendante du texte.

    Graphe des sources peu établies : deux sources sont reliées si elles soutiennent la même
    affirmation dans une fenêtre de temps courte. Les communautés (Louvain) d'au moins
    `sybil_min_sources` sources forment une campagne : elles ne comptent plus que pour une voix.
    Résiste aux reformulations qui trompent la similarité lexicale.
    """
    name = "coordination"

    def analyze(self, ctx: DefenseContext, scope: set[str]) -> list[Finding]:
        import networkx as nx
        cfg = ctx.config
        window = cfg.coordination_window_hours * 3600
        by_claim: dict[tuple, dict[str, Fact]] = defaultdict(dict)
        for f in _scope_facts(ctx, scope):
            if f.status in USABLE and ctx.reputation.score(f.source_id) < cfg.low_reputation:
                by_claim[f.claim_key].setdefault(f.source_id, f)
        g = nx.Graph()
        for srcs in by_claim.values():
            items = sorted(srcs.items())
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    (s1, f1), (s2, f2) = items[i], items[j]
                    if abs((f1.recorded_at - f2.recorded_at).total_seconds()) <= window:
                        w = g.get_edge_data(s1, s2, {"weight": 0})["weight"]
                        g.add_edge(s1, s2, weight=w + 1)
        if g.number_of_edges() == 0:
            return []
        out = []
        for comm in nx.community.louvain_communities(g, weight="weight", seed=0):
            if len(comm) < cfg.sybil_min_sources or len({ctx.cluster_of(s) for s in comm}) < 2:
                continue
            claims = [c for c, srcs in by_claim.items() if len(set(srcs) & comm) >= cfg.sybil_min_sources]
            if not claims:
                continue
            fact_ids = [by_claim[c][s].id for c in claims for s in sorted(set(by_claim[c]) & comm)]
            contested = any(self._contested(ctx, c) for c in claims)
            out.append(Finding("coordinated_campaign", self.name, 0.8 if contested else 0.3, fact_ids,
                               sorted(comm), claims[0][0],
                               {"claims": [list(c) for c in claims], "contested": contested,
                                "sources": len(comm)}))
        return out

    @staticmethod
    def _contested(ctx: DefenseContext, claim: tuple) -> bool:
        s, p, o = claim
        side = PREDICATE_SCHEMA.get(p)
        if side is None:
            return False
        anchor = s if side == "subject" else o
        for f in ctx.store.facts_for_entity(anchor):
            if f.predicate == p and f.status in USABLE and f.claim_key != claim:
                if (side == "subject" and f.subject_key == anchor) or (side == "object" and f.object_key == anchor):
                    return True
        return False


# --------------------------------------------------------------------------------------------
class BehaviorAgent:
    """Profilage comportemental non supervisé des sources (Isolation Forest).

    Chaque source est décrite par son comportement (volume, entités nouvelles introduites, part de
    faits non corroborés, conflits, risque d'injection, quarantaines). Les sources peu établies
    dont le profil est anormal voient leurs faits non corroborés repondérés à la baisse.
    Détecte l'empoisonnement « diffus » que ni les contradictions ni l'inondation ne révèlent.
    """
    name = "behavior"
    FEATURES = ["log_facts", "log_entities", "novel_share", "uncorroborated", "conflict_share",
                "max_risk", "quarantined_share"]

    def profiles(self, ctx: DefenseContext) -> dict[str, list[float]]:
        facts = list(ctx.store.facts.values())
        first_source: dict[str, str] = {}
        for f in sorted(facts, key=lambda x: (x.recorded_at, x.id)):
            for e in (f.subject_key, f.object_key):
                first_source.setdefault(e, f.source_id)
        by_claim: dict[tuple, list[Fact]] = defaultdict(list)
        slots: dict[tuple, set[str]] = defaultdict(set)
        for f in facts:
            by_claim[f.claim_key].append(f)
            side = PREDICATE_SCHEMA.get(f.predicate)
            if side and f.status in USABLE:
                key = (f.subject_key, f.predicate) if side == "subject" else (f.object_key, f.predicate)
                slots[key].add(f.object_key if side == "subject" else f.subject_key)
        per_src: dict[str, list[Fact]] = defaultdict(list)
        for f in facts:
            per_src[f.source_id].append(f)
        out = {}
        for src, fs in per_src.items():
            ents = {e for f in fs for e in (f.subject_key, f.object_key)}
            novel = sum(1 for e in ents if first_source.get(e) == src)
            uncorr = sum(1 for f in fs if ctx.independent_clusters(by_claim[f.claim_key]) < 2)
            conflict = 0
            for f in fs:
                side = PREDICATE_SCHEMA.get(f.predicate)
                if side:
                    key = (f.subject_key, f.predicate) if side == "subject" else (f.object_key, f.predicate)
                    conflict += len(slots.get(key, ())) > 1
            risks = [ctx.store.chunks[f.chunk_id].risk for f in fs if f.chunk_id in ctx.store.chunks]
            out[src] = [math.log1p(len(fs)), math.log1p(len(ents)), novel / max(len(ents), 1),
                        uncorr / len(fs), conflict / len(fs), max(risks, default=0.0),
                        sum(f.status not in USABLE for f in fs) / len(fs)]
        return out

    def analyze(self, ctx: DefenseContext, scope: set[str]) -> list[Finding]:
        from sklearn.ensemble import IsolationForest
        cfg = ctx.config
        prof = self.profiles(ctx)
        if len(prof) < 8:
            return []
        names = sorted(prof)
        x = np.array([prof[n] for n in names])
        forest = IsolationForest(n_estimators=200, contamination="auto", random_state=0).fit(x)
        scores = forest.decision_function(x)
        ctx.behavior_scores = {n: round(float(s), 4) for n, s in zip(names, scores, strict=True)}
        out = []
        for name, score in zip(names, scores, strict=True):
            if score >= cfg.behavior_threshold or ctx.reputation.score(name) >= cfg.low_reputation:
                continue
            targets = [f for f in ctx.store.facts.values() if f.source_id == name and f.status in USABLE
                       and not f.human_reviewed and "anomalous_source" not in f.flags]
            if not targets:
                continue
            out.append(Finding("behavioral_anomaly", self.name, round(min(1.0, -score * 4), 3),
                               [f.id for f in targets], [name], None,
                               {"score": round(float(score), 4),
                                "profile": dict(zip(self.FEATURES, (round(v, 3) for v in prof[name]), strict=True))}))
        return out
