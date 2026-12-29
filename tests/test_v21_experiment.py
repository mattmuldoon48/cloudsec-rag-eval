import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from cloudsec_rag.v2.dataset import Dataset, load_dataset
from cloudsec_rag.v2.experiment import benchmark
from cloudsec_rag.v2.neural import rerank
from cloudsec_rag.v2.semantic import encoder_inputs, retrieval


def test_end_to_end_no_model_required(tmp_path):
    root = Path(__file__).resolve().parents[1] / "data/v2"
    base = load_dataset(root)
    dev = Dataset(base.notes, base.cases[:75])
    held = load_dataset(root, challenge=True)
    tickets = Dataset(base.notes, held.cases[:5])
    queries = [c.question for c in dev.cases + tickets.cases]
    texts = encoder_inputs(base.notes, queries)
    vectors = np.random.default_rng(7).normal(size=(len(texts), 16))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    with threadpool_limits(limits=1):
        a, b = benchmark(dev, tickets, vectors, tmp_path)
    assert len(a["results"]) == 75
    assert len(b["results"]) == 5
    assert {r["fold"] for r in a["results"]} == set(range(5))
    assert all(r["fold"] is None for r in b["results"])
    assert len(b["results"][0]["rankings"]) == 9
    pairs = list(map(json.loads, (tmp_path / "training_pairs.jsonl").read_text().splitlines()))
    assert len(pairs) == b["training"]["pairs"]
    assert len({(r["question_id"], r["note_id"]) for r in pairs}) == len(pairs)
    assert {r["question_id"] for r in pairs} <= {c.id for c in dev.cases}
    assert {r["note_id"] for r in pairs} <= {n.id for n in dev.notes}
    assert len({r["question_id"] for r in pairs}) == b["training"]["questions"]
    with (
        np.load(tmp_path / "ranker.npz", allow_pickle=False) as w,
        np.load(tmp_path / "corpus.npz", allow_pickle=False) as cache,
    ):
        assert str(w["train"]) == b["training"]["fingerprint"]
        scores, features, _ = retrieval(
            dev.notes, queries[-5:], np.vstack([cache["vectors"], vectors[-5:]])
        )
        ids = rerank(scores["hybrid"], features, w)
        assert [[dev.notes[j].id for j in row[:5]] for row in ids] == [
            c["rankings"]["tuned"] for c in b["results"]
        ]


def test_export_audit_catches_swapped_provenance(tmp_path, monkeypatch):
    import runpy

    import pytest

    from cloudsec_rag.v2.dataset import Case, Note

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    verify = runpy.run_path(str(scripts / "audit_v21.py"))["verify_training"]
    notes = [Note(str(i), "title", "body", "https://example.com") for i in range(30)]
    pool = Dataset(notes, [Case("q", "Question?", {"0": "body"}, "Answer")])
    metadata = {
        "fingerprint": pool.fingerprint,
        "positive": 1,
        "random_unlisted": 6,
        "hard_unlisted": 9,
        "pairs": 16,
    }
    shortlist = {"q": [str(i) for i in range(20)]}
    pairs = [
        {
            "question_id": "q",
            "note_id": str(i),
            "listed": int(i == 0),
            "source": "reference" if i == 0 else "hard_unlisted" if i < 20 else "random_unlisted",
        }
        for i in [*range(10), *range(20, 26)]
    ]
    path = tmp_path / "pairs.jsonl"

    def check():
        path.write_text("\n".join(json.dumps(row) for row in pairs))
        return verify(pool, metadata, path, shortlist)

    assert check()["hard_unlisted"] == 9
    pairs[1]["note_id"] = "11"
    with pytest.raises(ValueError, match="Incorrect hard candidates"):
        check()
    pairs[1]["note_id"], pairs[-1]["note_id"] = "25", "1"
    with pytest.raises(ValueError, match="Random pair within shortlist"):
        check()
