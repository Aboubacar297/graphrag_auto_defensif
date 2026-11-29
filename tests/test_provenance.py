from graphrag_defensif.config import DefenseConfig
from graphrag_defensif.provenance import Ledger, ReputationBook

from conftest import make_clock


def test_ledger_chain_detects_tampering():
    led = Ledger(make_clock())
    for i in range(5):
        led.append("event", {"i": i})
    assert led.verify() == (True, None)
    led.entries[2]["payload"]["i"] = 99
    assert led.verify() == (False, 2)


def test_ledger_detects_deleted_entry():
    led = Ledger(make_clock())
    for i in range(4):
        led.append("event", {"i": i})
    del led.entries[1]
    ok, idx = led.verify()
    assert not ok and idx == 1


def test_reputation_beta_updates():
    book = ReputationBook(DefenseConfig())
    assert book.register("gov", "official").reputation == 0.9
    assert book.register("x", "weird-kind").kind == "unknown"
    assert book.score("x") == 0.5
    book.penalize("x", 2)
    assert round(book.score("x"), 3) == 0.25
    book.reward("x", 4)
    assert book.score("x") > 0.5
