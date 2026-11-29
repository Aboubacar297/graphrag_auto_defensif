from datetime import datetime, timedelta, timezone

import pytest

from graphrag_defensif import DefensiveGraphRAG


def make_clock(start=datetime(2026, 11, 29, 8, 0, tzinfo=timezone.utc)):
    t = [start]

    def tick():
        t[0] += timedelta(seconds=1)
        return t[0]
    return tick


@pytest.fixture
def rag():
    return DefensiveGraphRAG(clock=make_clock())


@pytest.fixture
def seeded(rag):
    """Deux sources fiables et indépendantes sur Acme Robotics."""
    rag.ingest("Acme Robotics a été fondée en 1998. Acme Robotics a son siège à Casablanca. "
               "Alice Martin est la PDG de Acme Robotics depuis 2015.", "registre-officiel", "official")
    rag.ingest("Since 2015, Alice Martin is the CEO of Acme Robotics. "
               "Acme Robotics is headquartered in Casablanca. Acme Robotics was founded in 1998.",
               "journal-eco", "news")
    rag.audit()
    return rag
