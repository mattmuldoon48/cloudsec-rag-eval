import json
import subprocess
import sys

import pytest

from cloudsec_rag.compare_runs import (
    check_regression,
    compare_run_files,
    question_summary,
    replay_retrieval,
)


_MISSING = object()


def test_compare_runs_includes_recall_faithfulness_and_latency(tmp_path):
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(
        json.dumps(
            {
                "retrieval_recall_at_k": 0.8,
                "average_faithfulness_score": 0.7,
                "average_latency_ms": 100.0,
            }
        ),
        encoding="utf-8",
    )
    right.write_text(
        json.dumps(
            {
                "retrieval_recall_at_k": 1.0,
                "average_faithfulness_score": 0.9,
                "average_latency_ms": 125.5,
            }
        ),
        encoding="utf-8",
    )

    diff = compare_run_files(left, right)

    assert diff["delta"]["recall_diff"] == 0.2
    assert diff["delta"]["faithfulness_diff"] == 0.2
    assert diff["delta"]["latency_diff_ms"] == 25.5


@pytest.mark.parametrize(
    ("side", "field", "invalid_value"),
    [
        pytest.param("left", "retrieval_recall_at_k", _MISSING, id="missing"),
        pytest.param("right", "average_faithfulness_score", None, id="null"),
        pytest.param("left", "average_latency_ms", "100", id="nonnumeric"),
        pytest.param("right", "retrieval_recall_at_k", True, id="boolean"),
        pytest.param("left", "average_faithfulness_score", float("nan"), id="nan"),
        pytest.param("right", "average_latency_ms", float("inf"), id="infinity"),
    ],
)
def test_compare_runs_rejects_invalid_required_metrics(
    tmp_path, side, field, invalid_value
):
    reports = {
        "left": {
            "retrieval_recall_at_k": 0.8,
            "average_faithfulness_score": 0.7,
            "average_latency_ms": 100.0,
        },
        "right": {
            "retrieval_recall_at_k": 1.0,
            "average_faithfulness_score": 0.9,
            "average_latency_ms": 125.5,
        },
    }
    if invalid_value is _MISSING:
        del reports[side][field]
    else:
        reports[side][field] = invalid_value

    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(json.dumps(reports["left"]), encoding="utf-8")
    right.write_text(json.dumps(reports["right"]), encoding="utf-8")

    with pytest.raises(ValueError) as error:
        compare_run_files(left, right)

    path = left if side == "left" else right
    assert str(error.value) == (
        f"{side} report {str(path)!r} has invalid field {field!r}; "
        "expected a finite real number"
    )


def test_regression_gate_passes_when_metrics_stay_within_thresholds():
    diff = {
        "delta": {
            "recall_diff": 0.0,
            "faithfulness_diff": -0.005,
            "latency_diff_ms": 250.0,
        }
    }

    result = check_regression(diff)

    assert result["passed"] is True
    assert result["failures"] == []


def test_regression_gate_fails_on_quality_or_latency_regression():
    diff = {
        "delta": {
            "recall_diff": -0.2,
            "faithfulness_diff": -0.15,
            "latency_diff_ms": 2500.0,
        }
    }

    result = check_regression(diff)

    assert result["passed"] is False
    assert len(result["failures"]) == 3


@pytest.mark.parametrize(
    ("threshold", "invalid_value"),
    [
        ("min_recall_delta", float("nan")),
        ("min_faithfulness_delta", float("nan")),
        ("max_latency_increase_ms", float("nan")),
        ("min_recall_delta", float("-inf")),
        ("max_latency_increase_ms", float("inf")),
        ("min_recall_delta", True),
        ("max_latency_increase_ms", False),
        ("min_faithfulness_delta", "0"),
        ("max_latency_increase_ms", None),
    ],
)
def test_regression_gate_rejects_invalid_thresholds(threshold, invalid_value):
    diff = {
        "delta": {
            "recall_diff": -0.2,
            "faithfulness_diff": -0.15,
            "latency_diff_ms": 2500.0,
        }
    }

    with pytest.raises(ValueError, match=threshold):
        check_regression(diff, **{threshold: invalid_value})


def _row(qid, retrieved=(), avoided=("noise",)):
    return {
        "question_id": qid,
        "question": f"Question {qid}?",
        "expected_doc_ids": ["source"],
        "avoided_doc_ids": list(avoided),
        "retrieved_doc_ids": list(retrieved),
    }


def _reports(tmp_path, before, after):
    paths = tmp_path / "baseline.json", tmp_path / "candidate.json"
    for path, rows in zip(paths, (before, after)):
        # The test questions have one expected source named "source".
        recall = (
            sum("source" in r.get("retrieved_doc_ids", []) for r in rows) / len(rows)
            if rows
            else 0
        )
        report = {
            "retrieval_recall_at_k": recall,
            "average_faithfulness_score": 0.9,
            "average_latency_ms": 100,
            "per_question_results": rows,
        }
        path.write_text(json.dumps(report), encoding="utf-8")
    return paths


def test_aggregate_only_reports_are_explicitly_unverified(tmp_path):
    diff = compare_run_files(*_reports(tmp_path, [], []))
    assert "Aggregate-only" in question_summary(diff)
    assert check_regression(diff)["passed"]


def test_question_order_and_duplicate_doc_ids_do_not_matter(tmp_path):
    first, second = _row("q1", ["source"]), _row("q2", avoided=[])
    before = [first, second]
    after = [second, {**first, "expected_doc_ids": ["source", "source"]}]
    diff = compare_run_files(*_reports(tmp_path, before, after))
    assert diff["questions"]["matched"] == 2
    assert diff["questions"]["checked"] == 1
    assert check_regression(diff)["passed"]


def test_old_reports_without_avoidance_labels_are_not_counted_as_passes(tmp_path):
    row = _row("q1")
    del row["avoided_doc_ids"]
    diff = compare_run_files(*_reports(tmp_path, [row], [row]))
    assert diff["questions"]["checked"] == 0
    assert "not assessed" in question_summary(diff)


@pytest.mark.parametrize(
    ("candidate", "message"),
    [
        ([], "Question IDs differ"),
        ([_row("other")], "Question IDs differ"),
        ([_row("q1"), _row("q1")], "duplicate question_id"),
        ([_row(" ")], "question_id"),
        ([{**_row("q1"), "question": "Rewritten?"}], "changed text"),
        ([{**_row("q1"), "expected_doc_ids": ["new"]}], "expected/avoided"),
        ([_row("q1", avoided=[])], "expected/avoided"),
        ([_row("q1", avoided=["source"])], "disjoint"),
        ([{**_row("q1"), "retrieved_doc_ids": "bad"}], "retrieved_doc_ids"),
        ([{**_row("q1"), "avoided_doc_ids": [None]}], "avoided_doc_ids"),
        (None, "per_question_results"),
    ],
)
def test_rejects_incomparable_or_malformed_rows(tmp_path, candidate, message):
    with pytest.raises(ValueError, match=message):
        compare_run_files(*_reports(tmp_path, [_row("q1")], candidate))


def test_new_avoided_pair_fails_even_when_total_passes_are_unchanged(tmp_path):
    before = [_row("q1", ["noise"]), _row("q2")]
    after = [
        _row("q1"),
        {**_row("q2", ["noise", "noise"]), "avoided_doc_ids_pass": True},
    ]
    diff = compare_run_files(*_reports(tmp_path, before, after))
    assert (
        diff["questions"]["baseline_passed"]
        == diff["questions"]["candidate_passed"]
        == 1
    )
    assert diff["questions"]["new_avoided_hits"] == {"q2": ["noise"]}
    assert not check_regression(diff)["passed"]
    assert check_regression(compare_run_files(*_reports(tmp_path, before, before)))[
        "passed"
    ]


def test_comparison_shows_tradeoff_while_gate_fails(tmp_path):
    paths = _reports(tmp_path, [_row("q1")], [_row("q1", ["noise"])])
    for script, status in (("compare_runs", 0), ("check_regression", 1)):
        result = subprocess.run(
            [sys.executable, f"scripts/{script}.py", *paths],
            capture_output=True,
            text=True,
        )
        assert result.returncode == status, result.stderr
        assert "1/1 -> 0/1" in result.stdout
        assert "q1" in result.stdout and "noise" in result.stdout
    assert "FAIL" in result.stdout


def test_invalid_comparison_is_an_input_error(tmp_path):
    paths = _reports(tmp_path, [_row("q1")], [_row("q2")])
    result = subprocess.run(
        [sys.executable, "scripts/check_regression.py", *paths],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "Question IDs differ" in result.stderr
    assert not result.stdout


def test_stale_recall_is_an_input_error(tmp_path):
    baseline, candidate = _reports(tmp_path, [_row("q1")], [_row("q1", ["source"])])
    data = json.loads(candidate.read_text(encoding="utf-8"))
    data["retrieval_recall_at_k"] = 0.75
    candidate.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="right report .*retrieval_recall_at_k"):
        compare_run_files(baseline, candidate)


def test_new_unwanted_document_on_an_already_failing_question(tmp_path):
    before = [_row("q1", ["doc-a"], avoided=["doc-a", "doc-b"])]
    after = [_row("q1", ["doc-b"], avoided=["doc-b", "doc-a"])]
    diff = compare_run_files(*_reports(tmp_path, before, after))
    assert diff["questions"]["new_avoided_hits"] == {"q1": ["doc-b"]}
    assert not check_regression(diff)["passed"]


def test_replay_truncates_chunks_before_deduplicating_documents(tmp_path):
    row = _row("q1", ["noise", "noise", "source"], avoided=[])
    path, _ = _reports(tmp_path, [row], [row])
    stats = replay_retrieval(path, 2)
    assert stats["retrieval_recall_at_k"] == 0
    assert stats["avoidance_checks"] == 0
    assert replay_retrieval(path, 3)["retrieval_recall_at_k"] == 1


@pytest.mark.parametrize("k", [0, -1, 2])
def test_replay_rejects_unavailable_depths(tmp_path, k):
    row = _row("q1", ["source"])
    path, _ = _reports(tmp_path, [row], [row])
    with pytest.raises(ValueError, match="positive|fewer than"):
        replay_retrieval(path, k)


def test_replay_requires_rankings(tmp_path):
    path, _ = _reports(tmp_path, [], [])
    with pytest.raises(ValueError, match="per-question results"):
        replay_retrieval(path, 4)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("retrieval_recall_at_k", 1.1),
        ("average_faithfulness_score", -0.01),
        ("average_latency_ms", -1),
    ],
)
def test_scores_and_latency_follow_report_bounds(tmp_path, field, value):
    before, after = _reports(tmp_path, [], [])
    data = json.loads(after.read_text(encoding="utf-8"))
    data[field] = value
    after.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        compare_run_files(before, after)


@pytest.mark.parametrize("invalid", [None, True, "0", float("nan"), _MISSING])
def test_gate_does_not_treat_invalid_deltas_as_no_change(invalid):
    delta = {"recall_diff": 0, "latency_diff_ms": 0}
    if invalid is not _MISSING:
        delta["faithfulness_diff"] = invalid
    with pytest.raises(ValueError, match="faithfulness_diff"):
        check_regression({"delta": delta})
