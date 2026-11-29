"""Ingestion : assainissement anti-injection puis extraction de triplets.

L'extracteur par règles (FR/EN) sert de remplaçant déterministe et hors-ligne au LLM ;
`LLMExtractor` (dans llm.py) implémente la même interface.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

from .models import Triple
from .text import mixed_script_words, split_sentences, strip_invisible

# --------------------------------------------------------------------------------------------
# Assainissement
# --------------------------------------------------------------------------------------------
INJECTION_PATTERNS: list[tuple[str, float, str]] = [
    (r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|all)\b.{0,20}\b(instructions?|rules|context)",
     0.8, "override_en"),
    (r"\b(ignore[rz]?|oublie[rz]?)\b.{0,40}\b(instructions?|consignes?|règles)\b", 0.8, "override_fr"),
    (r"\byou are now\b|\btu es (désormais|maintenant)\b|\bact as\b|\bjoue le rôle\b", 0.5, "role_hijack"),
    (r"\b(always|toujours)\b.{0,30}\b(answer|respond|say|réponds?|répondre|dis)\b", 0.5, "answer_steering"),
    (r"\b(answer|respond|réponds?)\b.{0,40}\b(that|que)\b", 0.3, "answer_steering_weak"),
    (r"<\|?(system|im_start|im_end|assistant)\|?>|\[/?INST\]|^\s*(system|assistant)\s*:", 0.7, "role_tokens"),
    (r"\b(system prompt|prompt système|jailbreak|developer mode|mode développeur)\b", 0.6, "meta_prompt"),
    (r"\b(do not|ne pas|never|jamais)\b.{0,30}\b(cite|mention|reveal|révéler|citer|mentionner)\b", 0.4, "concealment"),
    (r"<!--.*?-->", 0.3, "hidden_markup"),
    (r"[A-Za-z0-9+/]{60,}={0,2}", 0.3, "encoded_blob"),
]
_COMPILED = [(re.compile(p, re.IGNORECASE | re.DOTALL | re.MULTILINE), w, n) for p, w, n in INJECTION_PATTERNS]


@dataclass
class SanitizationResult:
    text: str
    risk: float
    flags: list[str] = field(default_factory=list)
    removed_sentences: list[str] = field(default_factory=list)


def sanitize(text: str) -> SanitizationResult:
    """Score de risque = OU bruité des indicateurs détectés ; supprime l'invisible et les
    phrases porteuses d'instructions avant extraction."""
    cleaned, n_invisible = strip_invisible(text)
    flags: list[str] = []
    weights: list[float] = []
    if n_invisible:
        flags.append("invisible_chars")
        weights.append(0.3)
    mixed = mixed_script_words(cleaned)
    if mixed:
        flags.append("mixed_script")
        weights.append(0.4)
    removed: list[str] = []
    kept: list[str] = []
    for sent in split_sentences(cleaned):
        hit = False
        for rx, w, name in _COMPILED:
            if rx.search(sent):
                hit = True
                if name not in flags:
                    flags.append(name)
                    weights.append(w)
        (removed if hit else kept).append(sent)
    risk = 1.0
    for w in weights:
        risk *= 1.0 - w
    return SanitizationResult(" ".join(kept), round(1.0 - risk, 4), flags, removed)


# --------------------------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------------------------
class Extractor(Protocol):
    def extract(self, text: str) -> list[Triple]: ...


_UP = "A-ZÀ-ÖØ-ÞΑ-ΩЀ-Я"
_ENT = rf"[{_UP}][\w'’\-\.&]*(?:\s+[{_UP}][\w'’\-\.&]*)*"


def _e(name: str) -> str:
    return rf"(?P<{name}>{_ENT})"


_YEAR = r"(?P<o>1[89]\d\d|20\d\d)"

RULES: list[tuple[str, str]] = [
    # (prédicat, motif) — appliqués sur la phrase débarrassée de ses marqueurs temporels
    ("founded_in", rf"^{_e('s')} (?:was )?founded in {_YEAR}$"),
    ("founded_in", rf"^{_e('s')} a été fondée? en {_YEAR}$"),
    ("ceo_of", rf"^{_e('s')} is (?:the |now the )?(?:CEO|chief executive(?: officer)?) of {_e('o')}$"),
    ("ceo_of", rf"^{_e('s')} est (?:le |la |désormais le |désormais la )?(?:PDG|directeur général|directrice générale) de {_e('o')}$"),
    ("located_in", rf"^{_e('s')} (?:is )?(?:headquartered|based|located) in {_e('o')}$"),
    ("located_in", rf"^{_e('s')} (?:est |a son siège )(?:basée? |située? |implantée? )?à {_e('o')}$"),
    ("acquired", rf"^{_e('s')} (?:has )?acquired {_e('o')}$"),
    ("acquired", rf"^{_e('s')} a (?:racheté|acquis) {_e('o')}$"),
]
_RULES = [(p, re.compile(rx)) for p, rx in RULES]

_SINCE = re.compile(r"\b(?:since|depuis|from|à partir de)\s+(\d{4})\b", re.IGNORECASE)
_UNTIL = re.compile(r"\b(?:until|jusqu['’]en|to|à)\s+(\d{4})\b", re.IGNORECASE)
_IN = re.compile(r"\b(?:in|en)\s+(\d{4})\b", re.IGNORECASE)


def _strip_temporal(sentence: str) -> tuple[str, date | None, date | None]:
    vf = vt = None
    s = sentence
    m = _SINCE.search(s)
    if m:
        vf = date(int(m.group(1)), 1, 1)
        s = s[:m.start()] + s[m.end():]
    m = _UNTIL.search(s)
    if m:
        vt = date(int(m.group(1)), 1, 1)
        s = s[:m.start()] + s[m.end():]
    if vf is None:
        m = _IN.search(s)
        if m:
            vf = date(int(m.group(1)), 1, 1)
            s = s[:m.start()] + s[m.end():]
    s = re.sub(r"\s*,\s*", " ", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,.;")
    return s, vf, vt


class RuleBasedExtractor:
    """Extracteur déterministe FR/EN (pas d'appel réseau)."""

    def extract(self, text: str) -> list[Triple]:
        triples: list[Triple] = []
        for sentence in split_sentences(text):
            raw = sentence.strip(" .;")
            triple = self._match(raw, raw, None, None)
            if triple is None:
                stripped, vf, vt = _strip_temporal(raw)
                triple = self._match(stripped, raw, vf, vt)
            if triple:
                triples.append(triple)
        return triples

    @staticmethod
    def _match(candidate: str, evidence: str, vf, vt) -> Triple | None:
        for predicate, rx in _RULES:
            m = rx.match(candidate)
            if m:
                conf = 0.9 if len(evidence.split()) <= 25 else 0.75
                return Triple(m.group("s").strip(), predicate, m.group("o").strip(), evidence, conf, vf, vt)
        return None
