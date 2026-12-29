"""Guard the independent transfer split and exact inputs to each blinded judgment."""

import json
import shutil
from pathlib import Path

import pytest

from cloudsec_rag.v22.suite import export_jsonl, file_hash
from cloudsec_rag.v23.engine import Engine, score_runs
from cloudsec_rag.v23.models import (
    blinded,
    evaluate,
    model_input,
    read_jsonl,
    read_votes,
    records,
)
from cloudsec_rag.v23.transfer import transfer

DATA = Path(__file__).resolve().parents[1] / "data"
V23 = DATA / "v23"
FOLDER = V23 / "generation"


@pytest.fixture(scope="module")
def entries():
    return records(DATA, None, FOLDER)


@pytest.fixture(scope="module")
def engine():
    return Engine(DATA)


def test_manifest():
    for key, expected in json.loads((V23 / "manifest.json").read_text())["sha256"].items():
        assert file_hash(V23 / key) == expected


def test_new_group(engine):
    cases, vec = transfer(DATA, engine)
    refs = [k for c in cases for k in c.evidence]
    assert len(set(refs)) == len(refs) == 90
    assert not set(refs).intersection(k for c in engine.tickets for k in c.evidence)
    runs = engine.batch(cases, vec, "transfer")
    assert runs["adaptive"] == json.loads((V23 / "transfer-baseline.json").read_text())
    summary = score_runs(runs)
    assert summary["adaptive"]["complete"] == summary["10"]["complete"] == 35
    assert summary["5"]["complete"] == 32


@pytest.mark.parametrize("edit", ["reuse", "evidence", "question", "reference"])
def test_transfer_rejects_edits(engine, tmp_path, edit):
    shutil.copytree(V23 / "tickets", tmp_path / "v23/tickets")
    for name in ("manifest.json", "policy.json", "transfer.npz"):
        shutil.copy(V23 / name, tmp_path / "v23")
    shutil.copytree(DATA / "v2", tmp_path / "v2")
    path = tmp_path / "v23/tickets/aws.jsonl"
    rows = read_jsonl(path)
    if edit == "reuse":
        rows[1]["evidence"] = rows[0]["evidence"]
    elif edit == "evidence":
        rows[0]["evidence"][next(iter(rows[0]["evidence"]))] = "unrelated"
    elif edit == "question":
        rows[0]["question"] = engine.tickets[0].question
    else:
        rows[0]["answer"] = "A different reference answer."
    export_jsonl(path, rows)
    with pytest.raises(ValueError):
        transfer(tmp_path, engine)


def test_model_sample_and_blinding(entries):
    assert len(entries) == 12
    for case, packet, answers in entries:
        assert case.question in model_input(packet)
        assert "<think>" not in model_input(packet)
        assert len(packet["context"]) == 5
        assert set(answers) == {"qwen", "qwen15", "qwen4"}
    a, keys = blinded(entries, "a")
    b, other = blinded(entries, "b")
    assert a != b and not set(keys).intersection(other)
    assert len(keys) == len(other) == 36
    assert all(set(r) == {"tag", "text"} for j in a + b for r in j["answers"])
    assert all(len(j["notes"]) == 5 for j in a + b)


def test_saved_judgments(entries):
    report = evaluate(entries, FOLDER)
    assert {m: v["both_correct_supported"] for m, v in report["models"].items()} == {
        "qwen": 0,
        "qwen15": 1,
        "qwen4": 4,
    }
    assert all(v["complete_context"] == 9 for v in report["models"].values())
    assert report["answers"] == 36 and report["grade_agreement"] == 35
    assert report["models"]["qwen4"]["both_correct_supported_and_cited"] == 3


@pytest.mark.parametrize("failure", ["missing", "duplicate", "invalid", "edited", "unknown"])
def test_stale_or_missing_votes(entries, tmp_path, failure):
    votes = read_jsonl(FOLDER / "votesa.jsonl")
    if failure == "missing":
        votes.pop()
    elif failure == "duplicate":
        votes[-1] = votes[0]
    elif failure == "invalid":
        votes[0]["supported"] = "yes"
    elif failure == "unknown":
        votes[0]["tag"] = "bad"
    else:
        case, item, answers = entries[0]
        updated = answers | {"qwen": answers["qwen"] | {"answer": "changed"}}
        entries = [(case, item, updated), *entries[1:]]
    export_jsonl(tmp_path / "votesa.jsonl", votes)
    with pytest.raises(ValueError):
        read_votes(entries, tmp_path, "a")
