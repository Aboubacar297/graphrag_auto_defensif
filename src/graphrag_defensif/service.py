"""Couche service : retriever pondéré par la confiance (multi-saut, « as of ») et générateur
qui exprime l'incertitude ou s'abstient."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from datetime import date

from .config import PREDICATE_SCHEMA, DefenseConfig
from .models import USABLE, Answer, Citation, Fact, FactStatus
from .store import TemporalGraphStore
from .text import canonical, detect_language

INTENT_KEYWORDS: dict[str, list[str]] = {
    "ceo_of": ["ceo", "pdg", "chief executive", "dirige", "dirigée", "dirigé", "directeur", "directrice",
               "run by", "runs", "leads", "led by", "patron"],
    "located_in": ["where", "où", "siège", "headquarter", "based", "located", "situé", "située", "basée", "basé"],
    "founded_in": ["when", "quand", "founded", "fondé", "fondée", "création", "what year", "quelle année"],
    "acquired": ["acquired", "acquis", "racheté", "rachetée", "bought", "acquisition", "rachat", "acquire"],
}
WH_TARGET = [("where", "located_in"), ("où", "located_in"), ("when", "founded_in"),
             ("quand", "founded_in"), ("what year", "founded_in"), ("quelle année", "founded_in")]


@dataclass
class Candidate:
    fact: Fact
    value_key: str
    value_name: str
    score: float
    hops: int
    path: list[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    entities: list[str]
    predicate: str | None
    candidates: list[Candidate]
    answer_side: str | None = None   # "subject" | "object"


class TrustWeightedRetriever:
    def __init__(self, store: TemporalGraphStore, config: DefenseConfig):
        self.store = store
        self.config = config

    # ---- compréhension de la question ----------------------------------------------------
    def link_entities(self, question: str) -> list[str]:
        q = f" {canonical(question)} "
        found = [k for k in self.store.names if k and not k.isdigit() and f" {k} " in q]
        found.sort(key=len, reverse=True)
        chosen: list[str] = []
        for k in found:
            if not any(k in c for c in chosen):
                chosen.append(k)
        if chosen:
            return chosen[:2]
        tokens = canonical(question).split()
        grams = [" ".join(tokens[i:i + n]) for n in (3, 2, 1) for i in range(len(tokens) - n + 1)]
        keys = [k for k in self.store.names if not k.isdigit()]
        for g in grams:
            m = difflib.get_close_matches(g, keys, n=1, cutoff=0.85)
            if m:
                return m
        return []

    @staticmethod
    def detect_predicate(question: str) -> str | None:
        q = question.casefold()
        for kw, pred in WH_TARGET:
            if re.search(rf"(^|\W){re.escape(kw)}(\W|$)", q):
                return pred
        for pred, kws in INTENT_KEYWORDS.items():
            if any(kw in q for kw in kws):
                return pred
        return None

    # ---- récupération --------------------------------------------------------------------
    def _usable(self, f: Fact, as_of: date | None) -> bool:
        return f.status in USABLE and (as_of is None or f.valid_at(as_of))

    def retrieve(self, question: str, as_of: date | None = None) -> RetrievalResult:
        entities = self.link_entities(question)
        predicate = self.detect_predicate(question)
        if not entities or predicate is None:
            return RetrievalResult(entities, predicate, [])
        cands: list[Candidate] = []
        side = None
        for e in entities:
            direct = [f for f in self.store.facts_for_entity(e)
                      if f.predicate == predicate and self._usable(f, as_of)]
            for f in direct:
                value_side = "object" if f.subject_key == e else "subject"
                side = side or value_side
                vk = f.object_key if value_side == "object" else f.subject_key
                vn = f.object if value_side == "object" else f.subject
                if vk in entities and len(entities) > 1:
                    continue
                cands.append(Candidate(f, vk, vn, f.trust, 1, [f.id]))
        if not cands:  # multi-saut : entité -> voisin -> prédicat recherché
            for e in entities:
                for bridge in self.store.facts_for_entity(e):
                    if not self._usable(bridge, as_of) or bridge.predicate == predicate:
                        continue
                    n = bridge.object_key if bridge.subject_key == e else bridge.subject_key
                    for f in self.store.facts_for_entity(n):
                        if f.predicate != predicate or not self._usable(f, as_of) or f.subject_key != n:
                            continue
                        score = min(bridge.trust, f.trust) * self.config.hop_decay
                        cands.append(Candidate(f, f.object_key, f.object, score, 2, [bridge.id, f.id]))
                        side = "object"
        cands.sort(key=lambda c: -c.score)
        return RetrievalResult(entities, predicate, cands[: self.config.top_k * 4], side)


# --------------------------------------------------------------------------------------------
TEMPLATES = {
    "fr": {
        ("ceo_of", "subject"): "Le PDG de {e} est {v}.",
        ("ceo_of", "object"): "{e} dirige {v}.",
        ("located_in", "object"): "{e} est basée à {v}.",
        ("located_in", "subject"): "Basée(s) à {e} : {v}.",
        ("founded_in", "object"): "{e} a été fondée en {v}.",
        ("founded_in", "subject"): "Fondée(s) en {e} : {v}.",
        ("acquired", "subject"): "{e} a été rachetée par {v}.",
        ("acquired", "object"): "{e} a racheté {v}.",
        "abstain": "Je ne dispose pas d'information suffisamment fiable pour répondre.",
        "uncertain": " Attention : information contestée ; autre(s) version(s) : {alts}.",
        "hop": "En passant par {b} : ",
    },
    "en": {
        ("ceo_of", "subject"): "The CEO of {e} is {v}.",
        ("ceo_of", "object"): "{e} is the CEO of {v}.",
        ("located_in", "object"): "{e} is headquartered in {v}.",
        ("located_in", "subject"): "Headquartered in {e}: {v}.",
        ("founded_in", "object"): "{e} was founded in {v}.",
        ("founded_in", "subject"): "Founded in {e}: {v}.",
        ("acquired", "subject"): "{e} was acquired by {v}.",
        ("acquired", "object"): "{e} acquired {v}.",
        "abstain": "I don't have sufficiently reliable information to answer.",
        "uncertain": " Warning: this is disputed; other version(s): {alts}.",
        "hop": "Via {b}: ",
    },
}


class TemplateGenerator:
    """Générateur déterministe : la confiance vient du graphe, jamais d'une auto-évaluation."""

    def __init__(self, store: TemporalGraphStore, config: DefenseConfig):
        self.store = store
        self.config = config

    def generate(self, question: str, result: RetrievalResult, as_of: date | None) -> Answer:
        lang = detect_language(question)
        t = TEMPLATES[lang]
        as_of_s = as_of.isoformat() if as_of else None
        groups: dict[str, list[Candidate]] = {}
        for c in result.candidates:
            groups.setdefault(c.value_key, []).append(c)
        ranked = sorted(groups.values(), key=lambda g: -max(c.score for c in g))
        if not ranked or max(c.score for c in ranked[0]) < self.config.min_trust_answer:
            return Answer(question, t["abstain"], 0.0, abstained=True, as_of=as_of_s)

        top = ranked[0]
        top_score = max(c.score for c in top)
        schema = PREDICATE_SCHEMA.get(result.predicate)
        multi = schema is None or schema == (result.answer_side or "object")
        alts = [g for g in ranked[1:] if max(c.score for c in g) >= self.config.min_trust_answer]

        if multi and alts:
            values = [top] + alts
            value_text = ", ".join(g[0].value_name for g in values)
            confidence = min(max(c.score for c in g) for g in values)
            uncertain, alternatives = False, []
        else:
            values = [top]
            value_text = top[0].value_name
            second = max((max(c.score for c in g) for g in ranked[1:]), default=0.0)
            confidence = top_score * (top_score / (top_score + second)) if second else top_score
            disputed = any(c.fact.status == FactStatus.DISPUTED for c in top)
            uncertain = disputed or bool(alts)
            alternatives = [{"value": g[0].value_name, "score": round(max(c.score for c in g), 3)}
                            for g in ranked[1:]]

        entity_name = self.store.entity_name(result.entities[0])
        key = (result.predicate, result.answer_side or "object")
        template = t.get(key) or t[(result.predicate, "object")]
        text = template.format(e=entity_name, v=value_text)
        if top[0].hops > 1:
            bridge = self.store.facts[top[0].path[0]]
            b = bridge.object if bridge.subject_key == result.entities[0] else bridge.subject
            text = t["hop"].format(b=b) + t[(result.predicate, "object")].format(e=b, v=value_text)
        if uncertain and alternatives:
            text += t["uncertain"].format(alts=", ".join(f"{a['value']} ({a['score']:.2f})" for a in alternatives))

        citations = []
        for g in values:
            for c in g:
                for fid in c.path:
                    f = self.store.facts[fid]
                    citations.append(Citation(f.id, f.source_id, round(f.trust, 3), f.evidence, f.status.value))
        uniq = {c.fact_id: c for c in citations}
        return Answer(question, text, confidence, False, uncertain, value_text, alternatives,
                      list(uniq.values()), as_of_s)
