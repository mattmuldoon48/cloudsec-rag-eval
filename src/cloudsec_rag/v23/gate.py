"""Compare frozen query sets by ticket ID. Recompute retrieval from the two ranked lists."""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path
from statistics import mean

from ..v2.dataset import _unique_object

SCHEMA = "cloudsec-run/v2.3"


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _not_number(token):
    raise ValueError(f"Non-finite JSON number {token}")


def load_run(path: Path | str) -> dict:
    """Read unambiguous JSON. compare() validates the row schema and alignment."""
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_not_number,
    )


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _number(value, name, *, count=False):
    valid = type(value) is int if count else type(value) in (int, float)
    _check(valid and 0 <= value <= sys.float_info.max, f"Invalid {name}")


def _index(run, label):
    _check(isinstance(run, dict) and run.get("schema") == SCHEMA, f"Invalid {label} schema")
    for name in ("method", "corpus"):
        _check(_text(run.get(name)), f"Invalid {label} {name}")
    if "split" in run:
        _check(_text(run["split"]), f"Invalid {label} split")
    rows = run.get("rows")
    _check(isinstance(rows, list) and rows, f"Empty or invalid {label} rows")
    index = {}
    for i, row in enumerate(rows):
        _check(isinstance(row, dict), f"Invalid {label} row {i}")
        key = row.get("id")
        _check(_text(key) and key not in index, f"Invalid or duplicate {label} id at row {i}")
        _check(_text(row.get("question")), f"Invalid {label} question for {key}")
        for name in ("required", "ranked"):
            ids = row.get(name)
            _check(
                isinstance(ids, list)
                and ids
                and all(map(_text, ids))
                and len(set(ids)) == len(ids),
                f"Invalid or duplicate {label} {name} IDs for {key}",
            )
        _number(row.get("words"), f"{label} words for {key}", count=True)
        _check(row["words"] > 0, f"Expected positive words for {key}")
        for name in ("latency_ms", "cost_usd"):
            if name in row:
                _number(row[name], f"{label} {name} for {key}")
        if "answer_correct" in row:
            _check(type(row["answer_correct"]) is bool, f"Invalid {label} answer_correct for {key}")
        index[key] = row
    return index


def _p95(values):
    """Linear interpolation at (n - 1) * .95, including the one-value case."""
    ordered = sorted(values)
    i, remainder = divmod(95 * (len(values) - 1), 100)
    if not remainder:
        return ordered[i]
    return ordered[i] + (ordered[i + 1] - ordered[i]) * Fraction(remainder, 100)


def _score(method, rows):
    coverage = {}
    for key, row in rows.items():
        hits = len(set(row["required"]).intersection(row["ranked"]))
        coverage[key] = Fraction(hits, len(row["required"]))
    scores = {
        "method": method,
        "count": len(rows),
        "complete": sum(v == 1 for v in coverage.values()),
        "recall": mean(coverage.values()),
        "mean_words": mean(Fraction(r["words"]) for r in rows.values()),
    }
    for field, metric, aggregate in (
        ("latency_ms", "p95_ms", _p95),
        ("cost_usd", "mean_cost_usd", mean),
        ("answer_correct", "answer_correct", sum),
    ):
        values = [r[field] for r in rows.values() if field in r]
        if field != "answer_correct":
            values = [Fraction(str(v)) for v in values]
        scores[metric] = aggregate(values) if len(values) == len(rows) else None
    return scores, coverage


def _public(scores):
    return {k: float(v) if isinstance(v, Fraction) else v for k, v in scores.items()}


def compare(
    baseline: dict,
    candidate: dict,
    *,
    max_lost=0,
    max_recall_drop=0,
    max_answer_lost=0,
    require_answers=False,
    max_p95_ms=None,
    max_mean_cost_usd=None,
    max_mean_words=None,
    max_p95_increase_ms=None,
    max_mean_cost_increase_usd=None,
) -> dict:
    """Raise ValueError for incomparable runs. Report budget failures without hiding paired losses."""
    _number(max_lost, "max_lost", count=True)
    _number(max_answer_lost, "max_answer_lost", count=True)
    _number(max_recall_drop, "max_recall_drop")
    _check(max_recall_drop <= 1, "max_recall_drop must be a fraction from 0 to 1")
    _check(type(require_answers) is bool, "Invalid require_answers")
    old, new = _index(baseline, "baseline"), _index(candidate, "candidate")
    _check(baseline["corpus"] == candidate["corpus"], "Corpus fingerprint differs")
    _check(baseline.get("split") == candidate.get("split"), "Split labels differ")
    _check(old.keys() == new.keys(), "Ticket IDs differ")
    for key in old:
        _check(old[key]["question"] == new[key]["question"], f"Question changed for {key}")
        _check(
            set(old[key]["required"]) == set(new[key]["required"]), f"References changed for {key}"
        )
    a, before = _score(baseline["method"], old)
    b, after = _score(candidate["method"], new)
    delta = {
        metric: (b[metric] - a[metric] if None not in (a[metric], b[metric]) else None)
        for metric in (
            "complete",
            "recall",
            "answer_correct",
            "mean_words",
            "p95_ms",
            "mean_cost_usd",
        )
    }
    lost = sorted(k for k in old if before[k] == 1 > after[k])
    gained = sorted(k for k in old if before[k] < 1 == after[k])
    failures = []
    if len(lost) > max_lost:
        failures.append(f"Lost {len(lost)} complete tickets, limit {max_lost}")
    drop = -delta["recall"]
    if drop > Fraction(str(max_recall_drop)):
        failures.append(f"Mean recall dropped by {float(drop):.6g}, limit {max_recall_drop}")

    answer_lost, answer_gained = [], []
    if None not in (a["answer_correct"], b["answer_correct"]):
        answer_lost = sorted(
            k for k in old if old[k]["answer_correct"] and not new[k]["answer_correct"]
        )
        answer_gained = sorted(
            k for k in old if new[k]["answer_correct"] and not old[k]["answer_correct"]
        )
        if len(answer_lost) > max_answer_lost:
            failures.append(f"Lost {len(answer_lost)} correct answers, limit {max_answer_lost}")
    elif require_answers or any("answer_correct" in r for run in (old, new) for r in run.values()):
        failures.append(
            "Answer checks require answer_correct on every baseline and candidate ticket"
        )

    # Exact rational comparisons keep decimal costs on their inclusive budget boundary.
    for metric, value, cap in (
        ("p95_ms", b["p95_ms"], max_p95_ms),
        ("mean_cost_usd", b["mean_cost_usd"], max_mean_cost_usd),
        ("mean_words", b["mean_words"], max_mean_words),
        ("p95_increase_ms", delta["p95_ms"], max_p95_increase_ms),
        ("mean_cost_increase_usd", delta["mean_cost_usd"], max_mean_cost_increase_usd),
    ):
        if cap is None:
            continue
        _number(cap, f"max_{metric}")
        if value is None:
            scope = "both runs" if "increase" in metric else "the candidate"
            failures.append(f"{metric} requires measurements for every ticket in {scope}")
        elif value > Fraction(str(cap)):
            failures.append(f"{metric} {float(value):.9g} exceeds {cap}")
    return {
        "passed": not failures,
        "failures": failures,
        "baseline": _public(a),
        "candidate": _public(b),
        "delta": _public(delta),
        "lost": lost,
        "gained": gained,
        "recall_decreased": sorted(k for k in old if before[k] > after[k]),
        "answer_lost": answer_lost,
        "answer_gained": answer_gained,
    }
