"""Banc d'essai : le système défendu doit battre nettement les GraphRAG naïfs."""
import pytest

from graphrag_defensif.bench import run_benchmark


@pytest.mark.parametrize("seed", [1, 7, 42])
def test_benchmark_defended_vs_naive(seed):
    r = run_benchmark(seed=seed)
    att = r["accuracy_attacked"]
    assert att["defended"] >= 0.93
    assert att["defended"] > att["naive_majority"] + 0.4
    assert r["accuracy_by_category"]["clean"]["defended"] >= 0.98
    assert r["accuracy_by_category"]["historical"]["defended"] == 1.0
    det = r["detection"]
    assert det["recall"] >= 0.95
    assert det["false_positive_rate"] <= 0.02
    assert det["repaired_tampered"] >= 6
    assert r["ledger_ok"]
