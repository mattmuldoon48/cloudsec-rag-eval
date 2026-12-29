from pathlib import Path

import numpy as np
import pytest

from cloudsec_rag.v2.dataset import Case, Dataset, Note
from cloudsec_rag.v2.experiment import summary
from cloudsec_rag.v2.semantic import _key, encoder_inputs
from cloudsec_rag.v22.depth import METHODS, cached_rankings, measure
from cloudsec_rag.v22.suite import rank


@pytest.fixture
def example():
    notes = [
        Note(f"n{i}", f"title {i}", "body" if i <= 5 else "longer\nbody", "https://example.org")
        for i in range(1, 22)
    ]
    cases = [
        Case("a", "First?", {"n1": "body", "n7": "body"}, "answer"),
        Case("b", "Second?", {"n1": "body", "n3": "body", "n21": "body"}, "answer"),
    ]
    data = Dataset(notes, cases)
    original = [n.id for n in notes[:20]]
    shuffled = original.copy()
    shuffled[1], shuffled[6] = shuffled[6], shuffled[1]
    ranks = {"hybrid": [original, original], "tuned": [shuffled, original]}
    top = {key: [row[:5] for row in rows] for key, rows in ranks.items()}
    return data, ranks, summary(data, top, "base")


def test_words_macro_recall_and_first_complete(example):
    report = measure(*example, "base")
    a, b = report["results"]
    assert a["hybrid"] == {"first_complete": 7, "words": [9, 15, 27, 35, 55, 75]}
    assert a["tuned"]["first_complete"] == 2
    assert b["hybrid"]["first_complete"] is b["tuned"]["first_complete"] is None
    metrics = {(r["method"], r["k"]): r for r in report["metrics"]}
    assert len(metrics) == 12
    assert metrics["hybrid", 5]["recall"] == round((1 / 2 + 2 / 3) / 2, 6)
    assert metrics["hybrid", 5]["complete"] == 0
    assert metrics["hybrid", 8]["complete"] == 1
    assert metrics["tuned", 5]["mean_words"] == 15.5
    assert metrics["tuned", 5]["complete"] == 1
    assert metrics["tuned", 20]["count"] == 2
    assert metrics["tuned", 20]["complete"] == 1


@pytest.mark.parametrize("method", METHODS)
def test_ordered_top_five_must_match_for_every_ticket(example, method):
    _, _, saved = example
    saved["results"][-1]["rankings"][method].reverse()
    with pytest.raises(ValueError, match=f"Top five differ for base/b/{method}"):
        measure(*example, "base")


def test_reject_changed_shortlist_and_evidence(example):
    _, rankings, saved = example
    rankings["tuned"][0][-1] = "n21"
    with pytest.raises(ValueError, match="changed the top 20"):
        measure(*example, "base")
    rankings["tuned"][0][-1] = "n20"
    saved["results"][0]["evidence"].pop("n7")
    with pytest.raises(ValueError, match="Stale ticket"):
        measure(*example, "base")


def test_cache_only_and_same_prefix_as_primary_run(example, tmp_path):
    data, _, _ = example
    questions = [c.question for c in data.cases]
    cache = tmp_path / "base.npz"
    with pytest.raises(ValueError, match="existing vector cache"):
        cached_rankings(data.notes, questions, {}, cache)
    assert not cache.exists()
    texts = encoder_inputs(data.notes, questions)
    np.savez(cache, key=_key(texts), vectors=np.eye(len(texts), 384, dtype=np.float32))
    with np.load(Path(__file__).resolve().parents[1] / "data/v22/frozen-v21.npz") as weights:
        full = cached_rankings(data.notes, questions, weights, cache)
        primary = rank(data.notes, questions, weights, METHODS, cache, None)
        with pytest.raises(ValueError, match="inputs changed"):
            cached_rankings(data.notes, questions[::-1], weights, cache)
    for method in METHODS:
        assert [r[:5] for r in full[method]] == primary[method]
        assert all(len(r) == 20 for r in full[method])
