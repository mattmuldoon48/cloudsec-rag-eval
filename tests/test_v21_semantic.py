import json
from pathlib import Path

import numpy as np
import pytest

from cloudsec_rag.v2 import neural
from cloudsec_rag.v2.answers import audit, signature
from cloudsec_rag.v2.dataset import Case, Dataset, Note, load_dataset
from cloudsec_rag.v2.expanded import expanded, separate
from cloudsec_rag.v2.experiment import extract, packet
from cloudsec_rag.v2.rank import lexical_scores
from cloudsec_rag.v2.semantic import (
    FEATURES,
    Index,
    _key,
    corpus_texts,
    embeddings,
    encoder_inputs,
    retrieval,
    verify_model,
)

DATA = Path(__file__).resolve().parents[1] / "data/v2"


def test_corpus_training_boundary():
    dev = expanded(DATA)
    tickets = load_dataset(DATA, challenge=True)
    training, exclusions = separate(dev, tickets)
    assert len(dev.cases) == 1000 and len(tickets.cases) == 60
    assert len(training.cases) * neural.PAIRS_PER_QUESTION >= 10000
    assert all(
        len(set(a.evidence) & set(b.evidence)) < 2 for a in training.cases for b in tickets.cases
    )
    assert len(dev.cases) == len(training.cases) + sum(
        v for k, v in exclusions.items() if k != "max_similarity"
    )
    assert {a.id for a in dev.cases}.isdisjoint({b.id for b in tickets.cases})


def test_exclusions():
    cases = [
        Case("a", "azure service outages today", {"1": "a", "2": "b"}, "a"),
        Case("b", "check cloud today", {"1": "a", "2": "b", "3": "c"}, "b"),
        Case("c", "backup recovery plans required now", {"3": "c"}, "c"),
        Case("d", "billing forecast delays", {"1": "a"}, "d"),
    ]
    hold = Case("ticket", "backup recovery plans required soon", {"1": "a", "2": "b"}, "e")
    remaining, stats = separate(Dataset([], cases), Dataset([], [hold]))
    assert remaining.cases == [cases[3]]
    assert (
        stats["same_evidence"]
        == stats["additional_shared_pairs"]
        == stats["additional_near_duplicates"]
        == 1
    )


def test_vector_cache_rejects_stale_and_malformed_inputs(tmp_path):
    path = tmp_path / "cache.npz"
    texts = ["example"]
    with pytest.raises(ValueError, match="requires"):
        embeddings(texts, cache=path)
    np.savez(path, key="different", vectors=np.ones((1, 384)))
    with pytest.raises(ValueError, match="changed"):
        embeddings(texts, cache=path)
    np.savez(path, key=_key(texts), vectors=np.zeros((1, 384)))
    with pytest.raises(ValueError, match="Invalid"):
        embeddings(texts, cache=path)
    np.savez(path, key=_key(texts), vectors=np.eye(1, 384))
    assert embeddings(texts, cache=path).shape == (1, 384)
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx/model.onnx").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Unexpected file"):
        verify_model(tmp_path)


def test_search_features_and_extraction():
    notes = [
        Note("x", "backup", "Backup data. Restore data.", "https://example.com"),
        Note("y", "cost", "Review expense.", "https://example.org"),
    ]
    queries = ["restore data", "expense"]
    texts = encoder_inputs(notes, queries)
    assert len(texts) == 7
    vectors = np.eye(7)
    vectors[5] = vectors[3]
    vectors[6] = vectors[4]
    scores, features, sent = retrieval(notes, queries, vectors, Index(notes))
    control = lexical_scores(corpus_texts(notes), queries)
    for key in control:
        np.testing.assert_allclose(scores[key], control[key])
    assert np.isfinite(features).all() and features.shape == (2, 2, len(FEATURES))
    assert features[0, 0, 5] == 1 and features[1, 1, 5] == 1
    rows = extract(queries, notes, sent, [[0, 1], [1, 0]], depth=1)
    assert rows[0]["extracts"][0]["text"] == "Restore data."
    assert rows[1]["extracts"][0]["note"] == "y"
    with pytest.raises(ValueError, match="Mismatched"):
        retrieval(notes, queries, vectors[:-1])


def test_pair_sampler_and_training(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 45, len(FEATURES)))
    hybrid = x[:, :, 0]
    labels = np.zeros_like(hybrid, dtype=bool)
    labels[:, [1, 2]] = True
    pairs = neural.sample_pairs(labels, hybrid)
    assert len(pairs) == 32 * 16
    np.testing.assert_array_equal(pairs, neural.sample_pairs(labels, hybrid))
    assert len(set(map(tuple, pairs[:, :2]))) == len(pairs)
    assert np.array_equal(pairs[:, 2] == 0, labels[pairs[:, 0], pairs[:, 1]])
    warm, tuned = neural.fit(x, pairs)
    assert not np.array_equal(warm["w0"], tuned["w0"])
    out = neural.rerank(hybrid, x, tuned)
    initial = np.argsort(-hybrid, axis=1)
    np.testing.assert_array_equal(out[:, 20:], initial[:, 20:])
    np.testing.assert_array_equal(np.sort(out, axis=1), np.sort(initial, axis=1))
    with pytest.raises(ValueError, match="feature order"):
        neural.logits(x, {**tuned, "features": []})
    with pytest.raises(ValueError, match="at least 30"):
        neural.sample_pairs(labels[:, :5], hybrid[:, :5])
    with pytest.raises(ValueError, match="one to four"):
        neural.sample_pairs(np.zeros_like(labels), hybrid)


def test_answer_audit_is_bound_to_ranked_context(tmp_path):
    row = {
        "id": "sample",
        "question": "Which note?",
        "answer": "first",
        "evidence": {"a": "one"},
        "rankings": {"tuned": ["a", "b"]},
    }
    notes = {key: {"title": key, "text": key + " one"} for key in "ab"}
    report = {"split": "challenge", "results": [row], "notes": notes}
    record = {
        "id": "sample",
        "answer": "first",
        "citations": ["a"],
        "grade": "correct",
        "supported": True,
        "reason": "covered",
        "signature": signature(row, notes),
    }
    assert set(packet(row, notes)) == {"id", "question", "context"}
    path = tmp_path / "reviews.jsonl"
    path.write_text(json.dumps(record))
    assert audit(report, path)["correct_rate"] == 1
    for update in (
        {"citations": ["z"]},
        {"signature": "stale"},
        {"supported": False},
        {"citations": []},
        {"id": "another"},
        {"grade": "wrong_grade"},
    ):
        path.write_text(json.dumps(record | update))
        with pytest.raises(ValueError):
            audit(report, path)
    path.write_text(json.dumps(record))
    row["rankings"]["tuned"].reverse()
    with pytest.raises(ValueError, match="Stale"):
        audit(report, path)
