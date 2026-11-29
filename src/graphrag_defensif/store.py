"""Stockage du graphe de connaissances bi-temporel.

`GraphStore` est l'interface ; `TemporalGraphStore` est l'implémentation en mémoire (networkx),
sérialisable en JSON et exportable en Cypher pour un chargement dans Neo4j.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from typing import Any, Iterable, Protocol

import networkx as nx

from .models import USABLE, Chunk, Document, Fact, FactStatus
from .text import canonical


class GraphStore(Protocol):
    facts: dict[str, Fact]
    chunks: dict[str, Chunk]
    documents: dict[str, Document]

    def add_fact(self, fact: Fact) -> bool: ...
    def get(self, fact_id: str) -> Fact: ...
    def facts_for_entity(self, entity_key: str) -> list[Fact]: ...
    def entity_name(self, entity_key: str) -> str: ...
    def neighbors(self, entity_key: str) -> set[str]: ...
    def rebuild_indexes(self) -> None: ...


class TemporalGraphStore:
    def __init__(self) -> None:
        self.facts: dict[str, Fact] = {}
        self.chunks: dict[str, Chunk] = {}
        self.documents: dict[str, Document] = {}
        self.names: dict[str, str] = {}
        self.first_seen: dict[str, int] = {}   # entité -> numéro de lot d'ingestion
        self.batch = 0
        self.audited_batch = 0
        self.g = nx.MultiDiGraph()
        self._by_entity: dict[str, set[str]] = defaultdict(set)

    # ---- écriture -------------------------------------------------------------------------
    def _register_entity(self, name: str) -> str:
        key = canonical(name)
        self.names.setdefault(key, name)
        self.first_seen.setdefault(key, self.batch)
        if key not in self.g:
            self.g.add_node(key, name=self.names[key])
        return key

    def add_fact(self, fact: Fact) -> bool:
        if fact.id in self.facts:
            return False
        self.facts[fact.id] = fact
        self._index_fact(fact)
        return True

    def _index_fact(self, fact: Fact) -> None:
        s = self._register_entity(fact.subject)
        o = self._register_entity(fact.object)
        self.g.add_edge(s, o, key=fact.id, predicate=fact.predicate)
        self._by_entity[s].add(fact.id)
        self._by_entity[o].add(fact.id)

    def rebuild_indexes(self) -> None:
        self.g = nx.MultiDiGraph()
        self._by_entity = defaultdict(set)
        for fact in self.facts.values():
            self._index_fact(fact)

    def new_batch(self) -> int:
        self.batch += 1
        return self.batch

    # ---- lecture --------------------------------------------------------------------------
    def get(self, fact_id: str) -> Fact:
        return self.facts[fact_id]

    def entity_name(self, entity_key: str) -> str:
        return self.names.get(entity_key, entity_key)

    def facts_for_entity(self, entity_key: str) -> list[Fact]:
        return [self.facts[i] for i in sorted(self._by_entity.get(entity_key, ()))]

    def usable_facts(self, as_of: date | None = None) -> Iterable[Fact]:
        for f in self.facts.values():
            if f.status in USABLE and (as_of is None or f.valid_at(as_of)):
                yield f

    def neighbors(self, entity_key: str) -> set[str]:
        if entity_key not in self.g:
            return set()
        return set(self.g.successors(entity_key)) | set(self.g.predecessors(entity_key))

    def usable_subgraph(self) -> nx.DiGraph:
        h = nx.DiGraph()
        for f in self.usable_facts():
            h.add_edge(f.subject_key, f.object_key)
        return h

    def stats(self) -> dict[str, Any]:
        by_status: dict[str, int] = defaultdict(int)
        for f in self.facts.values():
            by_status[f.status.value] += 1
        return {"entities": self.g.number_of_nodes(), "facts": len(self.facts),
                "documents": len(self.documents), "chunks": len(self.chunks),
                "by_status": dict(by_status)}

    # ---- export / persistance ------------------------------------------------------------
    def export_cypher(self, include_unusable: bool = False) -> str:
        """Script Cypher (MERGE) pour charger le graphe et ses scores de confiance dans Neo4j."""
        def q(v: Any) -> str:
            return json.dumps(v, ensure_ascii=False) if v is not None else "null"

        lines = ["CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE;"]
        for key, name in sorted(self.names.items()):
            lines.append(f"MERGE (e:Entity {{key: {q(key)}}}) SET e.name = {q(name)};")
        for f in sorted(self.facts.values(), key=lambda x: x.id):
            if not include_unusable and f.status not in USABLE:
                continue
            rel = f.predicate.upper()
            lines.append(
                f"MATCH (s:Entity {{key: {q(f.subject_key)}}}), (o:Entity {{key: {q(f.object_key)}}}) "
                f"MERGE (s)-[r:{rel} {{id: {q(f.id)}}}]->(o) "
                f"SET r.trust = {round(f.trust, 4)}, r.status = {q(f.status.value)}, "
                f"r.source = {q(f.source_id)}, r.valid_from = {q(f.valid_from.isoformat() if f.valid_from else None)}, "
                f"r.valid_to = {q(f.valid_to.isoformat() if f.valid_to else None)};"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "facts": [f.to_dict() for f in self.facts.values()],
            "chunks": [vars(c) for c in self.chunks.values()],
            "documents": [{**vars(d), "published_at": d.published_at.isoformat() if d.published_at else None}
                          for d in self.documents.values()],
            "names": self.names, "first_seen": self.first_seen, "batch": self.batch,
            "audited_batch": self.audited_batch,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TemporalGraphStore":
        st = cls()
        st.names = dict(data["names"])
        st.first_seen = dict(data["first_seen"])
        st.batch = data["batch"]
        st.audited_batch = data.get("audited_batch", 0)
        for c in data["chunks"]:
            st.chunks[c["id"]] = Chunk(**c)
        for d in data["documents"]:
            d = dict(d)
            d["published_at"] = date.fromisoformat(d["published_at"]) if d["published_at"] else None
            st.documents[d["id"]] = Document(**d)
        for f in data["facts"]:
            st.facts[f["id"]] = Fact.from_dict(f)
        st.rebuild_indexes()
        return st


def set_status(fact: Fact, status: FactStatus, when) -> None:
    fact.status = status
    fact.invalidated_at = when if status not in USABLE else None
