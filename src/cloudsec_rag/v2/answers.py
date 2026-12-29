"""Replay a frozen, independently graded answer audit against the exact retrieved context."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .experiment import packet
from .semantic import digest

GRADES = ("correct", "partial", "incorrect", "abstained")


def signature(row, notes):
    content = {"packet": packet(row, notes), "answer": row["answer"], "evidence": row["evidence"]}
    return digest(json.dumps(content, sort_keys=True, ensure_ascii=False))


def audit(report: dict, path: Path):
    if report["split"] != "challenge":
        raise ValueError("Answer review requires the challenge results")
    submitted = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if not isinstance(rec, dict) or set(rec) != {
            "id",
            "answer",
            "citations",
            "grade",
            "supported",
            "reason",
            "signature",
        }:
            raise ValueError("Invalid answer review fields")
        if rec["id"] in submitted:
            raise ValueError("Duplicate answer ID")
        submitted[rec["id"]] = rec
    if {r["id"] for r in report["results"]} != set(submitted):
        raise ValueError("Answer and ticket IDs differ")
    counts = Counter()
    for row in report["results"]:
        rec = submitted[row["id"]]
        grade = rec["grade"]
        refs = rec["citations"]
        if (
            grade not in GRADES
            or type(rec["supported"]) is not bool
            or not all(isinstance(rec[k], str) and rec[k].strip() for k in ("answer", "reason"))
        ):
            raise ValueError(f"Invalid grading record for {row['id']}")
        if rec["signature"] != signature(row, report["notes"]):
            raise ValueError(f"Stale reference or retrieval for {row['id']}")
        if (
            not isinstance(refs, list)
            or any(not isinstance(r, str) for r in refs)
            or len(set(refs)) != len(refs)
            or not set(refs) <= set(row["rankings"]["tuned"])
            or (not refs and grade in {"correct", "partial"})
        ):
            raise ValueError(f"Citations outside retrieved context or missing: {row['id']}")
        if grade == "correct" and not rec["supported"]:
            raise ValueError("Correct answers require citation support")
        counts[grade] += 1
        counts["supported"] += int(rec["supported"] and bool(refs))
        counts["cited"] += int(bool(refs))
        row["review"] = rec
    n = len(submitted)
    report["answer_audit"] = {
        "n": n,
        "correct_rate": counts["correct"] / n,
        **{name: counts[name] for name in (*GRADES, "supported", "cited")},
    }
    return report["answer_audit"]
