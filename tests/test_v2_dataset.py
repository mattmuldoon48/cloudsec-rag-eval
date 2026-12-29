import json
from pathlib import Path

import pytest

from cloudsec_rag.evaluate_retrieval import load_eval_questions
from cloudsec_rag.ingest import load_raw_documents
from cloudsec_rag.v2.dataset import export_v1, load_dataset

NOTE = {
    "id": "aws_a",
    "title": "Roles",
    "text": "Use roles.",
    "url": "https://docs.aws.amazon.com/iam",
}
CASE = {
    "id": "case_a",
    "question": "Which identity?",
    "evidence": {"aws_a": "roles"},
    "answer": "Roles.",
}


def write_rows(folder, *rows):
    folder.mkdir(exist_ok=True)
    path = folder / "a.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def sample(tmp_path):
    write_rows(tmp_path / "sources", NOTE)
    write_rows(tmp_path / "cases", CASE)
    return tmp_path


@pytest.mark.parametrize(
    "folder, change, error",
    [
        ("sources", {"url": "http://docs.aws.amazon.com/iam"}, "official URL"),
        ("sources", {"url": "https://docs.aws.amazon.com.example.org/x"}, "official URL"),
        ("sources", {"url": "https://learn.microsoft.com/iam"}, "official URL"),
        ("sources", {"id": "../escape"}, "invalid or duplicate ID"),
        ("cases", {"notes": "extra"}, "expected exactly"),
        ("cases", {"answer": " "}, "invalid answer"),
        ("cases", {"evidence": {}}, "evidence mapping"),
        ("cases", {"evidence": {"missing": "roles"}}, "unknown source"),
        ("cases", {"evidence": {"aws_a": "Roles"}}, "evidence missing"),
        ("cases", {"evidence": {"aws_a": " "}}, "evidence missing"),
    ],
)
def test_invalid_record_identifies_file_and_line(sample, folder, change, error):
    base = NOTE if folder == "sources" else CASE
    write_rows(sample / folder, base | change)
    with pytest.raises(ValueError, match=rf"a\.jsonl:1: .*{error}"):
        load_dataset(sample)


@pytest.mark.parametrize(
    "folder, row, error",
    [
        ("cases", CASE, "duplicate ID"),
        ("cases", dict(CASE, id="case_b", question="WHICH identity!"), "duplicate question"),
        (
            "sources",
            dict(NOTE, id="aws_b", text="Other.", url=NOTE["url"] + "/#x"),
            "duplicate note",
        ),
        (
            "sources",
            dict(NOTE, id="aws_b", text="use ROLES!", url=NOTE["url"] + "2"),
            "duplicate note",
        ),
    ],
)
def test_duplicates_across_files(sample, folder, row, error):
    (sample / folder / "b.jsonl").write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_dataset(sample)


def test_duplicate_evidence_key_cannot_silently_replace_a_label(sample):
    path = sample / "cases/a.jsonl"
    path.write_text('{"evidence":{"aws_a":"first","aws_a":"roles"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key aws_a"):
        load_dataset(sample)


def test_reordering_does_not_change_group_or_fingerprint(sample):
    other = {
        "id": "gcp_b",
        "title": "Logs",
        "text": "Keep logs.",
        "url": "https://cloud.google.com/logging",
    }
    write_rows(sample / "sources", NOTE, other)
    write_rows(sample / "cases", dict(CASE, evidence={"gcp_b": "logs", "aws_a": "roles"}))
    before = load_dataset(sample)
    write_rows(sample / "sources", other, NOTE)
    case = dict(CASE, evidence={"aws_a": "roles", "gcp_b": "logs"})
    write_rows(sample / "cases", case)
    after = load_dataset(sample)
    assert before.cases[0].scope == "mixed"
    assert before.cases[0].group == after.cases[0].group
    assert before.fingerprint == after.fingerprint
    write_rows(sample / "cases", dict(case, answer="Updated reference."))
    assert load_dataset(sample).fingerprint != before.fingerprint


def test_corpus_coverage_and_v1_round_trip(tmp_path):
    data = load_dataset(Path(__file__).resolve().parents[1] / "data/v2")
    assert len(data.notes) >= 100 and len(data.cases) >= 300
    assert {"aws", "azure", "gcp", "nist", "mixed"} <= {c.scope for c in data.cases}
    assert {1, 2, 3} <= {len(c.evidence) for c in data.cases}
    assert {k for c in data.cases for k in c.evidence} == {n.id for n in data.notes}

    target = tmp_path / "export"
    export_v1(data, target)
    docs = load_raw_documents(target / "raw_docs", target / "doc_manifest.json")
    questions = load_eval_questions(target / "eval.jsonl")
    assert {d.doc_id: (d.text, d.title, d.source_url) for d in docs} == {
        n.id: (n.text, n.title, n.url) for n in data.notes
    }
    assert all(not d.is_official and d.source_type == "source_note" for d in docs)
    for q, c in zip(questions, data.cases, strict=True):
        assert (q.id, q.question) == (c.id, c.question)
        assert q.expected_doc_ids == sorted(c.evidence)
        assert sorted(q.expected_answer_points) == sorted(c.evidence.values())
    with pytest.raises(FileExistsError):
        export_v1(data, target)
