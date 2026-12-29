import json
import runpy
import sys
from pathlib import Path

import pytest

from cloudsec_rag.v2.dataset import Case, Dataset, Note
from cloudsec_rag.v2.experiment import save, summary
from cloudsec_rag.v22 import blinding
from cloudsec_rag.v22.assessment import SYSTEMS, annotation_key, read_jsonl
from cloudsec_rag.v22.generate import SYSTEM, binding
from cloudsec_rag.v22.suite import digest, export_jsonl, packet


@pytest.fixture
def run(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    frozen = data / "v22/reviews"
    frozen.mkdir(parents=True)
    out.mkdir()
    (data / "v22/rubric.md").write_text("Grade independently.", encoding="utf-8")
    (frozen / "substitutions.jsonl").touch()
    fresh = Dataset(
        [Note(n, n, n.upper(), f"https://example.org/{n}") for n in "abcde"],
        [Case(f"ticket{i:02}", f"Question {i}?", {"a": "A"}, "A") for i in range(60)],
    )
    settings = {"models": ["qwen", "tinyllama"], "max_tokens": 160}
    protocol = {
        "generation": settings,
        "methods": ["hybrid"],
        "sources": {"providers": ["test"]},
        "fresh_per_provider": {"1": 60},
    }
    monkeypatch.setattr(blinding, "load", lambda _: (None, fresh, None, protocol, {}))
    save(data / "v22/protocol.json", protocol)
    save(data / "v22/splits.json", {"fresh": fresh.fingerprint})
    report = summary(fresh, {"hybrid": [list("abcde")] * 60}, "fresh")
    packets = [packet(report, row) for row in report["results"]]
    export_jsonl(out / "packets.jsonl", packets)
    save(
        out / "retrieval.json",
        {
            "reports": {
                "fresh": report,
                "base": {"results": []},
                "expanded": {"results": [], "notes": {}},
            },
            "checks": {"packets_sha256": digest(packets)},
            "protocol": protocol,
        },
    )
    for index, model in enumerate(SYSTEMS):
        rows = []
        for p in packets:
            record = {"id": p["id"], "model": model, "answer": f"Candidate {index}"}
            if model == "assistant":
                record["binding"] = digest([SYSTEM, p])
            else:
                record.update(
                    binding=binding(model, p, settings),
                    seconds=1,
                    stop="stop",
                    tokens={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                )
            rows.append(record)
        export_jsonl(out / f"{model}.jsonl", reversed(rows))
    return data, out, tmp_path / "blind", tmp_path / "records"


def mark(blind):
    for path in blind.glob("[1-6][ab].jsonl"):
        votes = [
            {"tag": tag, "grade": "partial", "supported": True, "reason": path.stem[-1] + answer}
            for row in read_jsonl(path)
            for tag, answer in row["answers"].items()
        ]
        export_jsonl(blind / f"votes{path.name}", reversed(votes))


def test_cli_round_trip_with_frozen_assistant(run, monkeypatch):
    data, out, blind, records = run
    (out / "assistant.jsonl").rename(data / "v22/reviews/responses.jsonl")
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))

    def cli(*args):
        script = str(scripts / "review_v22.py")
        monkeypatch.setattr(
            sys,
            "argv",
            [script, *args, "--data", str(data), "--out", str(out), "--blind", str(blind)],
        )
        runpy.run_path(script, run_name="__main__")

    cli("export")
    expected = {f"{i}{r}.jsonl" for i in range(1, 7) for r in "ab"}
    assert {p.name for p in blind.iterdir()} == expected | {"rubric.md"}
    a, b = [read_jsonl(blind / f"1{r}.jsonl")[0] for r in "ab"]
    assert a == {
        "question": "Question 0?",
        "reference": "A",
        "notes": ["a. A", "b. B", "c. C", "d. D", "e. E"],
        "answers": {"9a9818f": "Candidate 2", "ffb648f": "Candidate 0", "e9d9ed2": "Candidate 1"},
    }
    assert list(a["answers"]) == ["9a9818f", "ffb648f", "e9d9ed2"]
    assert list(b["answers"]) == ["ae04e76", "06d0d82", "f165150"]
    mark(blind)
    cli("import", "--records", str(records))
    votes = read_jsonl(records / "votes.jsonl")
    answers = read_jsonl(records / "responses.jsonl")
    packets = read_jsonl(out / "packets.jsonl")
    rows = json.loads((out / "retrieval.json").read_text())["reports"]["fresh"]["results"]
    assert len(answers) == len(votes) == 180
    assert (records / "substitutions.jsonl").read_bytes() == b""
    for i, (review, answer) in enumerate(zip(votes, answers, strict=True)):
        assert review["binding"] == annotation_key(rows[i // 3], packets[i // 3], answer)
        assert [v["reason"] for v in review["votes"]] == [r + answer["answer"] for r in "ab"]
        assert all("tag" not in v for v in review["votes"])
    with pytest.raises(FileExistsError):
        blinding.export_reviews(data, out, blind)
    with pytest.raises(FileExistsError):
        blinding.import_reviews(*run)


@pytest.mark.parametrize("change", ["missing", "duplicate", "stale"])
def test_export_requires_all_bound_answers(run, change):
    data, out, blind, _ = run
    path = out / "tinyllama.jsonl"
    rows = read_jsonl(path)
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[-1] = rows[0]
    else:
        rows[0]["binding"] = "old"
    export_jsonl(path, rows)
    with pytest.raises(ValueError, match="tinyllama"):
        blinding.export_reviews(data, out, blind)
    assert not blind.exists()


@pytest.mark.parametrize(
    "change", ["input", "answer", "reference", "duplicate", "missing", "invalid"]
)
def test_import_rejects_drift_or_bad_marks_without_writing(run, change):
    data, out, blind, records = run
    blinding.export_reviews(data, out, blind)
    mark(blind)
    if change == "reference":
        path = out / "retrieval.json"
        report = json.loads(path.read_text())
        report["reports"]["fresh"]["results"][0]["evidence"] = {"b": "B"}
        save(path, report)
    else:
        path = {"input": blind / "6b.jsonl", "answer": out / "assistant.jsonl"}.get(
            change, blind / "votes6b.jsonl"
        )
        rows = read_jsonl(path)
        if change == "input":
            rows[0]["answers"] = dict(reversed(rows[0]["answers"].items()))
        elif change == "answer":
            rows[0]["answer"] = "new"
        elif change == "duplicate":
            rows[-1] = rows[0]
        elif change == "missing":
            rows.pop()
        else:
            rows[0]["supported"] = "true"
        export_jsonl(path, rows)
    with pytest.raises(ValueError):
        blinding.import_reviews(*run)
    assert not records.exists()
