"""GraphRAG auto-défensif agentique (v2)."""
from .config import DefenseConfig
from .models import Answer, AuditReport, Fact, FactStatus, Finding
from .system import DefensiveGraphRAG, IngestReport

__all__ = ["DefenseConfig", "DefensiveGraphRAG", "IngestReport", "Answer", "AuditReport",
           "Fact", "FactStatus", "Finding"]
__version__ = "2.0.0"
