"""Utilitaires texte : normalisation défensive, squelettes anti-homoglyphes, similarité."""
from __future__ import annotations

import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Caractères invisibles et de contrôle bidirectionnel utilisés pour cacher des instructions.
INVISIBLE_RE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\u00ad]")

# Homoglyphes courants (cyrillique / grec -> latin). Suffisant pour les attaques usuelles.
CONFUSABLES = str.maketrans({
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
    "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0423": "Y", "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0458": "j", "\u0455": "s", "\u0391": "A", "\u0392": "B",
    "\u0395": "E", "\u0396": "Z", "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O",
    "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X", "\u03bf": "o", "\u03b1": "a", "\u03bd": "v",
})

LEGAL_SUFFIXES = {"inc", "corp", "corporation", "sa", "sas", "sarl", "ltd", "llc", "gmbh", "plc"}


def strip_invisible(text: str) -> tuple[str, int]:
    """Supprime les caractères invisibles ; renvoie (texte, nombre supprimé)."""
    cleaned, n = INVISIBLE_RE.subn("", text)
    return cleaned, n


def skeleton(text: str) -> str:
    """Forme canonique résistante aux homoglyphes (NFKC + table de confusables)."""
    return unicodedata.normalize("NFKC", text).translate(CONFUSABLES)


def _script(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, "")
    for script in ("LATIN", "CYRILLIC", "GREEK"):
        if name.startswith(script):
            return script
    return "OTHER"


def mixed_script_words(text: str) -> list[str]:
    """Mots mélangeant plusieurs alphabets (signe classique d'usurpation d'entité)."""
    out = []
    for word in re.findall(r"\w+", text):
        scripts = {s for s in (_script(c) for c in word) if s}
        if len(scripts) > 1:
            out.append(word)
    return out


def canonical(name: str) -> str:
    """Clé canonique d'entité : squelette, minuscules, sans ponctuation ni suffixe juridique."""
    s = skeleton(name).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    tokens = [t for t in s.split() if t]
    while tokens and tokens[-1] in LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def chunk_text(text: str, max_chars: int = 400) -> list[str]:
    """Découpe en blocs de phrases n'excédant pas max_chars."""
    chunks: list[str] = []
    current = ""
    for sent in split_sentences(text):
        if current and len(current) + len(sent) + 1 > max_chars:
            chunks.append(current)
            current = sent
        else:
            current = f"{current} {sent}".strip()
    if current:
        chunks.append(current)
    return chunks


def similarity_matrix(texts: list[str]) -> np.ndarray:
    """Similarité cosinus TF-IDF sur n-grammes de caractères (robuste aux petites variations)."""
    if len(texts) < 2:
        return np.ones((len(texts), len(texts)))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    try:
        m = vec.fit_transform([skeleton(t) for t in texts])
    except ValueError:  # vocabulaire vide
        return np.eye(len(texts))
    return cosine_similarity(m)


def detect_language(text: str) -> str:
    t = text.casefold()
    fr_markers = ("qui ", "quel", "quelle", "où", "quand", "est-ce", " le ", " la ", " de ",
                  "pdg", "siège", "fondé", "racheté", "é", "è", "à")
    return "fr" if sum(m in t for m in fr_markers) >= 2 else "en"
