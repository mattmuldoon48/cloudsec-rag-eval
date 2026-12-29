import json
import runpy
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from cloudsec_rag.v2.dataset import Case, Dataset, Note
from cloudsec_rag.v2.semantic import _key, encoder_inputs
from cloudsec_rag.v22 import search

ROOT = Path(__file__).resolve().parents[1]


def test_search_cli_uses_only_new_question(tmp_path, monkeypatch, capsys):
    notes = [
        Note(f"n{i}", f"Policy {i}", "Review accounts. Rotate keys.", f"https://example.org/{i}")
        for i in range(21)
    ]
    old = Dataset(notes[:1], [Case("old", "First?", {}, "hidden")])
    fresh = Dataset(notes, [Case("fresh", "Second?", {}, "hidden")])
    with np.load(ROOT / "data/v22/frozen-v21.npz", allow_pickle=False) as saved:
        weights = dict(saved)
    monkeypatch.setattr(search, "load", lambda _: (old, fresh, weights, {}, {}))
    texts = encoder_inputs(notes, ["First?", "Second?"])
    vectors = np.eye(len(texts), 384, dtype=np.float32)
    # The live question matches note 20 and the first sentence of note 3.
    vectors[len(notes) + 2 * 3] = vectors[20]
    vectors[-2:] = vectors[:2]
    cache = tmp_path / "expanded.npz"
    np.savez(cache, key=_key(texts), vectors=vectors)
    original = cache.read_bytes()

    class FakeMiniLM:
        def __init__(self, model):
            assert model == tmp_path

        def encode(self, questions):
            assert questions == ["MFA?"]
            return vectors[[20]]

    monkeypatch.setattr(search, "MiniLM", FakeMiniLM)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    script = str(ROOT / "scripts/search_v22.py")

    def run(*args):
        base = [script, "MFA?", "--model", str(tmp_path), "--cache", str(tmp_path)]
        monkeypatch.setattr(sys, "argv", [*base, *args])
        runpy.run_path(script, run_name="__main__")
        return capsys.readouterr().out

    hits = json.loads(run("--json"))
    assert [row["rank"] for row in hits] == [1, 2, 3, 4, 5]
    assert [row["id"] for row in hits] == ["n20", "n0", "n1", "n2", "n3"]
    assert hits[0] == {"rank": 1, **asdict(notes[20])}
    assert (
        run("--k", "1")
        == "[1] Policy 20 (n20)\nReview accounts. Rotate keys.\nhttps://example.org/20\n\n"
    )
    tuned = json.loads(run("--method", "tuned", "--k", "20", "--json"))
    assert len(tuned) == 20
    assert [row["id"] for row in tuned[:5]] == ["n20", "n3", "n0", "n1", "n2"]
    assert cache.read_bytes() == original


@pytest.mark.parametrize(
    "question,k,message",
    [("   ", 5, "non-empty"), ("MFA?", 0, "--k"), ("MFA?", 21, "--k"), ("MFA?", 1, "Missing")],
)
def test_invalid_search_never_builds_cache(tmp_path, question, k, message):
    cache = tmp_path / "expanded.npz"
    with pytest.raises(ValueError, match=message):
        search.search(question, data=tmp_path, model=tmp_path, cache=cache, k=k)
    assert not cache.exists()
