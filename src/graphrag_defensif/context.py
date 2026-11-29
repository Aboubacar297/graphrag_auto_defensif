"""Tableau noir partagé par les agents : état du graphe, registre, réputation, confiance."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from .config import DefenseConfig
from .models import USABLE, Fact, FactStatus
from .provenance import Ledger, ReputationBook
from .store import TemporalGraphStore, set_status

PENALTY_FLAGS = {"centrality_spike": 0.6, "sybil": 0.5, "coordinated": 0.5, "anomalous_source": 0.7}
DISPUTED_FACTOR = 0.7


@dataclass
class DefenseContext:
    store: TemporalGraphStore
    ledger: Ledger
    reputation: ReputationBook
    config: DefenseConfig
    clock: Callable[[], datetime]
    clusters: dict[str, str] = field(default_factory=dict)   # source -> représentant du cluster
    rewarded: set[str] = field(default_factory=set)
    penalized: set[str] = field(default_factory=set)
    behavior_scores: dict[str, float] = field(default_factory=dict)

    # ---- indépendance des sources (union-find) -------------------------------------------
    def cluster_of(self, source_id: str) -> str:
        root = source_id
        while self.clusters.get(root, root) != root:
            root = self.clusters[root]
        return root

    def merge_sources(self, sources: list[str]) -> bool:
        roots = sorted({self.cluster_of(s) for s in sources})
        if len(roots) < 2:
            return False
        for r in roots[1:]:
            self.clusters[r] = roots[0]
        return True

    def cluster_members(self, source_id: str) -> list[str]:
        root = self.cluster_of(source_id)
        known = set(self.reputation.sources) | set(self.clusters)
        return sorted(s for s in known if self.cluster_of(s) == root)

    # ---- confiance ------------------------------------------------------------------------
    def claim_support(self, facts: list[Fact]) -> float:
        """OU bruité sur les clusters indépendants : un cluster compte une seule fois."""
        best: dict[str, float] = {}
        for f in facts:
            if f.status not in USABLE:
                continue
            c = self.cluster_of(f.source_id) if self.config.sybil_clustering else f.source_id
            best[c] = max(best.get(c, 0.0), self.reputation.score(f.source_id) * f.extraction_confidence)
        p = 1.0
        for v in best.values():
            p *= 1.0 - v
        return 1.0 - p

    def independent_clusters(self, facts: list[Fact]) -> int:
        return len({self.cluster_of(f.source_id) for f in facts if f.status in USABLE})

    def recompute_trust(self) -> None:
        by_claim: dict[tuple, list[Fact]] = defaultdict(list)
        for f in self.store.facts.values():
            by_claim[f.claim_key].append(f)
        for facts in by_claim.values():
            support = self.claim_support(facts)
            for f in facts:
                if f.status not in USABLE:
                    f.trust = 0.0
                    continue
                t = support * (DISPUTED_FACTOR if f.status == FactStatus.DISPUTED else 1.0)
                for flag, factor in PENALTY_FLAGS.items():
                    if flag in f.flags:
                        t *= factor
                f.trust = round(t, 4)

    # ---- mutation journalisée -------------------------------------------------------------
    def commit(self, fact: Fact, kind: str, reason: str, **extra) -> None:
        self.ledger.record_fact(kind, fact, reason=reason, **extra)

    def change_status(self, fact: Fact, status: FactStatus, reason: str) -> bool:
        if fact.status == status:
            return False
        set_status(fact, status, self.clock())
        self.commit(fact, f"fact_{status.value}", reason)
        return True
