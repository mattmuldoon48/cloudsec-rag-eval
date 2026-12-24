from __future__ import annotations

import json
import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

from .metrics import recall_at_k


@dataclass(frozen=True)
class _Question:
    text: str
    expected: frozenset[str]
    avoided: frozenset[str]
    ranking: tuple[str, ...]

    @property
    def hits(self) -> frozenset[str]:
        return self.avoided.intersection(self.ranking)


def _doc_ids(values: Any, field: str) -> tuple[str, ...]:
    if not isinstance(values, list) or any(
        not isinstance(doc, str) or not doc.strip() for doc in values
    ):
        raise ValueError(f"{field} must be a list of nonblank document IDs")
    return tuple(values)


def _questions(report: dict, side: str, path: Path) -> dict[str, _Question]:
    rows = report.get("per_question_results", [])
    source = f"{side} report {str(path)!r} per_question_results"
    if not isinstance(rows, list):
        raise ValueError(f"{source} must be a list")
    questions = {}
    for index, row in enumerate(rows):
        location = f"{source}[{index}]"
        if not isinstance(row, dict):
            raise ValueError(f"{location} must be an object")
        for field in ("question_id", "question"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{location}.{field} must be a nonblank string")
        qid = row["question_id"]
        if qid in questions:
            raise ValueError(f"{location} has duplicate question_id {qid!r}")
        expected = frozenset(
            _doc_ids(row.get("expected_doc_ids"), f"{location}.expected_doc_ids")
        )
        avoided = frozenset(
            _doc_ids(row.get("avoided_doc_ids", []), f"{location}.avoided_doc_ids")
        )
        retrieved = _doc_ids(
            row.get("retrieved_doc_ids"), f"{location}.retrieved_doc_ids"
        )
        if not expected or expected & avoided:
            raise ValueError(
                f"{location}.expected_doc_ids must be nonempty and disjoint from avoided_doc_ids"
            )
        questions[qid] = _Question(row["question"], expected, avoided, retrieved)
    if questions:
        recall = sum(
            recall_at_k(q.ranking, q.expected) for q in questions.values()
        ) / len(questions)
        if round(report["retrieval_recall_at_k"], 4) != round(recall, 4):
            raise ValueError(
                f"{side} report {str(path)!r} retrieval_recall_at_k does not match "
                f"the per-question rankings (expected {recall:.4f})"
            )
    return questions


def replay_retrieval(path: Path, k: int) -> dict:
    """Rescore the first k chunks of a saved run without generating new answers."""
    if k < 1:
        raise ValueError("k must be positive")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    _validated_metrics(data, "input", path)
    questions = _questions(data, "input", path)
    if not questions:
        raise ValueError("Replay requires per-question results")
    missed = []
    avoided_hits = {}
    scores = []
    checked = 0
    for qid, question in questions.items():
        if len(question.ranking) < k:
            raise ValueError(f"Question {qid!r} has fewer than {k} saved chunks")
        # A document can occupy multiple ranks. Truncate before deduplicating.
        ranking = question.ranking[:k]
        score = recall_at_k(ranking, question.expected)
        scores.append(score)
        if score < 1:
            missed.append(qid)
        if question.avoided:
            checked += 1
            if hits := question.avoided.intersection(ranking):
                avoided_hits[qid] = sorted(hits)
    return {
        "k": k,
        "questions": len(questions),
        "retrieval_recall_at_k": round(sum(scores) / len(scores), 4),
        "missed_questions": missed,
        "avoidance_checks": checked,
        "avoided_hits": avoided_hits,
    }


def _compare_questions(left: dict[str, _Question], right: dict[str, _Question]) -> dict:
    if left.keys() != right.keys():
        raise ValueError(
            "Question IDs differ between reports. "
            f"Missing from candidate: {sorted(left.keys() - right.keys())}. "
            f"Extra in candidate: {sorted(right.keys() - left.keys())}."
        )
    checked = baseline_passed = candidate_passed = 0
    new_hits = {}
    for qid in sorted(left):
        before, after = left[qid], right[qid]
        if (
            before.text != after.text
            or before.expected != after.expected
            or before.avoided != after.avoided
        ):
            raise ValueError(
                f"Question {qid!r} changed text or expected/avoided document IDs"
            )
        if not before.avoided:
            continue
        checked += 1
        baseline_passed += not before.hits
        candidate_passed += not after.hits
        if added := after.hits - before.hits:
            new_hits[qid] = sorted(added)
    return {
        "matched": len(left),
        "checked": checked,
        "baseline_passed": baseline_passed,
        "candidate_passed": candidate_passed,
        "new_avoided_hits": new_hits,
    }


def question_summary(diff: dict) -> str:
    stats = diff["questions"]
    if not stats["matched"]:
        return "Aggregate-only comparison. Question identity and avoided documents were not assessed."
    prefix = f"Matched questions: {stats['matched']}. Avoided-document checks: "
    count = stats["checked"]
    if not count:
        return prefix + "not assessed (none configured)."
    return (
        prefix
        + f"{stats['baseline_passed']}/{count} -> {stats['candidate_passed']}/{count} passed."
    )


def _validated_metrics(data: Any, side: str, path: Path) -> dict[str, Real]:
    metrics: dict[str, Real] = {}
    for field in (
        "retrieval_recall_at_k",
        "average_faithfulness_score",
        "average_latency_ms",
    ):
        value = data.get(field) if isinstance(data, dict) else None
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or (isinstance(value, float) and not math.isfinite(value))
        ):
            raise ValueError(
                f"{side} report {str(path)!r} has invalid field {field!r}; "
                "expected a finite real number"
            )
        if value < 0 or (field != "average_latency_ms" and value > 1):
            raise ValueError(
                f"{side} report {str(path)!r} has out-of-range field {field!r}"
            )
        metrics[field] = value
    return metrics


def compare_run_files(left: Path, right: Path) -> dict:
    with left.open("r", encoding="utf-8") as handle:
        left_data = json.load(handle)
    with right.open("r", encoding="utf-8") as handle:
        right_data = json.load(handle)

    left_metrics = _validated_metrics(left_data, "left", left)
    right_metrics = _validated_metrics(right_data, "right", right)

    return {
        "questions": _compare_questions(
            _questions(left_data, "left", left), _questions(right_data, "right", right)
        ),
        "left": {
            "path": str(left),
            "retrieval_recall_at_k": left_metrics["retrieval_recall_at_k"],
            "average_faithfulness_score": left_metrics["average_faithfulness_score"],
            "average_latency_ms": left_metrics["average_latency_ms"],
        },
        "right": {
            "path": str(right),
            "retrieval_recall_at_k": right_metrics["retrieval_recall_at_k"],
            "average_faithfulness_score": right_metrics["average_faithfulness_score"],
            "average_latency_ms": right_metrics["average_latency_ms"],
        },
        "delta": {
            "recall_diff": round(
                right_metrics["retrieval_recall_at_k"]
                - left_metrics["retrieval_recall_at_k"],
                4,
            ),
            "faithfulness_diff": round(
                right_metrics["average_faithfulness_score"]
                - left_metrics["average_faithfulness_score"],
                4,
            ),
            "latency_diff_ms": round(
                right_metrics["average_latency_ms"]
                - left_metrics["average_latency_ms"],
                2,
            ),
        },
    }


def _validate_gate_number(name: str, value: Any) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite real number")


def check_regression(
    diff: dict[str, Any],
    min_recall_delta: float = -0.01,
    min_faithfulness_delta: float = -0.01,
    max_latency_increase_ms: float = 1000.0,
) -> dict[str, Any]:
    for name, threshold in (
        ("min_recall_delta", min_recall_delta),
        ("min_faithfulness_delta", min_faithfulness_delta),
        ("max_latency_increase_ms", max_latency_increase_ms),
    ):
        _validate_gate_number(name, threshold)

    delta = diff.get("delta")
    for field in ("recall_diff", "faithfulness_diff", "latency_diff_ms"):
        value = delta.get(field) if isinstance(delta, dict) else None
        _validate_gate_number(field, value)
    recall_diff = delta["recall_diff"]
    faithfulness_diff = delta["faithfulness_diff"]
    latency_diff_ms = delta["latency_diff_ms"]

    failures: list[str] = []
    for qid, docs in diff.get("questions", {}).get("new_avoided_hits", {}).items():
        failures.append(f"{qid} newly retrieved avoided documents: {docs}")
    if recall_diff < min_recall_delta:
        failures.append(
            f"retrieval recall regressed by {recall_diff}; allowed minimum delta is {min_recall_delta}"
        )
    if faithfulness_diff < min_faithfulness_delta:
        failures.append(
            f"faithfulness regressed by {faithfulness_diff}; allowed minimum delta is {min_faithfulness_delta}"
        )
    if latency_diff_ms > max_latency_increase_ms:
        failures.append(
            f"latency increased by {latency_diff_ms} ms; allowed maximum increase is {max_latency_increase_ms} ms"
        )

    return {
        "passed": not failures,
        "failures": failures,
        "thresholds": {
            "min_recall_delta": min_recall_delta,
            "min_faithfulness_delta": min_faithfulness_delta,
            "max_latency_increase_ms": max_latency_increase_ms,
        },
    }
