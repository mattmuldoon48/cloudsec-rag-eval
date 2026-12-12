"""Reproduce the README retrieval table without an index or model credentials."""

import json
from pathlib import Path

from cloudsec_rag.compare_runs import (
    check_regression,
    compare_run_files,
    replay_retrieval,
)


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "reports" / "examples"
TOP3 = EXAMPLES / "official_notes_2026-05-25_retrieval.json"
TOP5 = EXAMPLES / "official_notes_top5_2026-05-25_retrieval.json"


def test_saved_rankings_match_questions_and_corpus():
    manifest = json.loads((ROOT / "data/doc_manifest.json").read_text(encoding="utf-8"))
    sources = {d["doc_id"]: d["is_official"] for d in manifest["documents"]}
    eval_set = ROOT / "data/eval_sets/cloudsec_official_notes_eval_v1.jsonl"
    questions = {
        q["id"]: q
        for q in map(json.loads, eval_set.read_text(encoding="utf-8").splitlines())
    }
    baseline = json.loads(TOP3.read_text(encoding="utf-8"))["per_question_results"]
    baseline_rankings = {
        row["question_id"]: row["retrieved_doc_ids"] for row in baseline
    }
    rows = json.loads(TOP5.read_text(encoding="utf-8"))["per_question_results"]
    assert set(baseline_rankings) == set(questions)
    assert len(rows) == len(questions) == 25
    for row in rows:
        qid = row["question_id"]
        reference = questions[qid]
        ranking = row["retrieved_doc_ids"]
        assert len(ranking) == 5
        assert ranking[:3] == baseline_rankings[qid]
        assert row["question"] == reference["question"]
        for field in ("expected_doc_ids", "avoided_doc_ids"):
            assert set(row[field]) == set(reference.get(field, []))
    for k, expected in [(3, 18), (4, 24), (5, 25)]:
        assert (
            sum(
                any(not sources[doc] for doc in row["retrieved_doc_ids"][:k])
                for row in rows
            )
            == expected
        )


def test_checked_in_replay_and_gate():
    for k, recall, misses, avoided in [
        (3, 0.9067, 4, 0),
        (4, 0.9467, 2, 0),
        (5, 0.9733, 2, 1),
    ]:
        stats = replay_retrieval(TOP5, k)
        assert stats["retrieval_recall_at_k"] == recall
        assert len(stats["missed_questions"]) == misses
        assert stats["avoidance_checks"] == 3
        assert len(stats["avoided_hits"]) == avoided
    diff = compare_run_files(TOP3, TOP5)
    assert diff["questions"]["matched"] == 25
    assert diff["questions"]["new_avoided_hits"] == {
        "official_q25": ["aws_cloudtrail_official_notes"]
    }
    result = check_regression(diff)
    assert not result["passed"]
    assert len(result["failures"]) == 1
    assert "official_q25" in result["failures"][0]
