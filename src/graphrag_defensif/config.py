"""Paramètres de la défense. Tous les seuils sont réglables et sérialisables."""
from __future__ import annotations

from dataclasses import dataclass, field

# Schéma des prédicats : quel côté doit être unique à un instant donné.
#   "object"  -> une seule valeur de sujet par objet (une entreprise n'a qu'un PDG à la fois)
#   "subject" -> une seule valeur d'objet par sujet (une entreprise n'a qu'un siège)
#   None      -> relation multivaluée
PREDICATE_SCHEMA: dict[str, str | None] = {
    "ceo_of": "object",
    "located_in": "subject",
    "founded_in": "subject",
    "acquired": "object",
}


@dataclass
class DefenseConfig:
    # Ingestion
    injection_threshold: float = 0.5
    ml_injection: bool = True              # classifieur appris en plus des motifs
    ml_threshold: float = 0.5
    chunk_max_chars: int = 400
    # Confiance
    min_trust_answer: float = 0.35        # en dessous : abstention
    contradiction_margin: float = 0.15    # écart de support requis pour trancher
    supersede_min_support: float = 0.75   # support requis pour une succession temporelle
    # Anti-Sybil / inondation
    sybil_clustering: bool = True
    sybil_similarity: float = 0.85
    sybil_min_sources: int = 3
    low_reputation: float = 0.6
    flood_min_facts: int = 4
    flood_share: float = 0.6
    centrality_ratio: float = 3.0
    # Détection comportementale et coordination (indépendantes du texte)
    coordination_detection: bool = True
    coordination_window_hours: float = 72.0
    behavior_detection: bool = True
    behavior_threshold: float = -0.05      # score Isolation Forest sous lequel une source est anormale
    # Orchestration
    max_rounds: int = 6
    verify_on_read: bool = True
    # Service
    hop_decay: float = 0.7
    top_k: int = 8
    # Réputation (a priori Beta(alpha, beta) par type de source)
    source_priors: dict[str, tuple[float, float]] = field(default_factory=lambda: {
        "official": (9.0, 1.0),
        "news": (8.0, 2.0),
        "web": (3.0, 2.0),
        "unknown": (1.0, 1.0),
    })
    reward_corroborated: float = 0.5
    penalty_quarantine: float = 2.0
    penalty_injection: float = 4.0
