import json
import subprocess
import sys
from pathlib import Path

import pytest

from cloudsec_rag.v23.gate import SCHEMA, compare, load_run

CLI = Path(__file__).resolve().parents[1] / "scripts/gate_v23.py"


def run():
    return {
        "schema": SCHEMA,
        "corpus": "demo",
        "method": "fixed",
        "rows": [
            {
                "id": "a",
                "question": "First?",
                "required": ["w", "x"],
                "ranked": ["x", "w"],
                "words": 10,
            },
            {
                "id": "b",
                "question": "Second?",
                "required": ["y", "z"],
                "ranked": ["x", "z"],
                "words": 20,
            },
        ],
    }


def test_paired_losses_cannot_be_hidden_by_gains_or_aggregate_claims():
    other = run()
    other["method"] = "adaptive"
    other["rows"][0]["ranked"] = ["w"]
    other["rows"][1]["ranked"] = ["x", "z", "y"]
    other["rows"][1]["required"].reverse()
    other["rows"].reverse()
    other["summary"] = {"complete": 2, "recall": 1}
    result = compare(run(), other)
    assert not result["passed"]
    assert result["lost"] == ["a"]
    assert result["gained"] == ["b"]
    assert result["baseline"]["recall"] == result["candidate"]["recall"] == 0.75
    assert result["candidate"]["complete"] == 1
    assert compare(run(), other, max_lost=1)["passed"]


def test_partial_recall_and_inclusive_budget():
    other = run()
    other["rows"][1]["ranked"] = ["x"]
    report = compare(run(), other, max_recall_drop=0.24)
    assert not report["passed"]
    assert report["lost"] == []
    assert report["recall_decreased"] == ["b"]
    assert report["delta"]["recall"] == -0.25
    assert compare(run(), other, max_recall_drop=0.25)["passed"]


def test_paired_answer_regression_and_missing_answers():
    a, b = run(), run()
    assert not compare(a, b, require_answers=True)["passed"]
    for i in range(2):
        a["rows"][i]["answer_correct"] = i == 0
        b["rows"][i]["answer_correct"] = i == 1
    result = compare(a, b)
    assert not result["passed"] and result["answer_lost"] == ["a"]
    assert result["answer_gained"] == ["b"] and result["delta"]["answer_correct"] == 0
    assert compare(a, b, max_answer_lost=1)["passed"]
    del b["rows"][1]["answer_correct"]
    assert not compare(a, b, max_answer_lost=2)["passed"]
    assert not compare(a, run())["passed"]


def test_linear_p95_exact_cost_and_deltas():
    a, b = run(), run()
    for i in range(2):
        a["rows"][i].update(latency_ms=10, cost_usd=0.1)
        b["rows"][i].update(latency_ms=30 - i * 20, cost_usd=0.1 if i else 0.2)
    budgets = {
        "max_mean_words": 15,
        "max_p95_ms": 29,
        "max_mean_cost_usd": 0.15,
        "max_p95_increase_ms": 19,
        "max_mean_cost_increase_usd": 0.05,
    }
    r = compare(a, b, **budgets)
    assert r["passed"] and r["candidate"]["p95_ms"] == 29 and r["delta"]["mean_cost_usd"] == 0.05
    assert len(compare(a, b, **{k: 0 for k in budgets})["failures"]) == len(budgets)
    b["rows"] = b["rows"][:1]
    assert compare(b, b)["candidate"]["p95_ms"] == 30


def test_optional_metrics_fail_closed_when_requested():
    b = run()
    b["rows"][0].update(latency_ms=1, cost_usd=0)
    r = compare(run(), b, max_p95_ms=10, max_mean_cost_usd=0)
    assert r["candidate"]["p95_ms"] is None and len(r["failures"]) == 2
    b["rows"][1].update(latency_ms=1, cost_usd=0)
    assert compare(run(), b, max_p95_ms=10, max_mean_cost_usd=0)["passed"]
    assert not compare(run(), b, max_p95_increase_ms=10)["passed"]
    assert not compare(run(), b, max_mean_cost_increase_usd=0)["passed"]


@pytest.mark.parametrize(
    "where,edit",
    [
        ("run", {"corpus": "changed"}),
        ("run", {"split": "alternate"}),
        ("run", {"schema": "v2"}),
        ("run", {"rows": []}),
        ("run", {"rows": [None]}),
        ("run", {"method": " "}),
        ("row", {"id": "b"}),
        ("row", {"id": "unknown"}),
        ("row", {"question": "Other?"}),
        ("row", {"required": ["w"]}),
        ("row", {"required": ["w", "w", "x"]}),
        ("row", {"required": []}),
        ("row", {"ranked": []}),
        ("row", {"ranked": ["x", "x"]}),
        ("row", {"ranked": [None]}),
        ("row", {"ranked": [" "]}),
        ("row", {"ranked": [{}]}),
        ("row", {"words": 0}),
        ("row", {"words": 1.5}),
        ("row", {"words": True}),
        ("row", {"cost_usd": False}),
        ("row", {"cost_usd": None}),
        ("row", {"latency_ms": -10}),
        ("row", {"latency_ms": float("nan")}),
        ("row", {"cost_usd": float("inf")}),
        ("row", {"answer_correct": 1}),
    ],
)
def test_invalid_or_incomparable_inputs(where, edit):
    b = run()
    (b if where == "run" else b["rows"][0]).update(edit)
    with pytest.raises(ValueError):
        compare(run(), b)


@pytest.mark.parametrize(
    "kw",
    [
        {"max_lost": True},
        {"max_recall_drop": 1.01},
        {"max_answer_lost": -1},
        {"max_mean_cost_usd": float("nan")},
        {"max_p95_ms": float("inf")},
        {"max_mean_words": -1},
        {"max_p95_increase_ms": -1},
        {"max_mean_cost_increase_usd": -0.1},
    ],
)
def test_invalid_budgets(kw):
    with pytest.raises(ValueError):
        compare(run(), run(), **kw)


def test_json_and_cli_exit_codes(tmp_path):
    baseline, candidate = tmp_path / "old.json", tmp_path / "new.json"

    def execute(*args):
        return subprocess.run(
            [sys.executable, str(CLI), str(baseline), str(candidate), *args],
            cwd=tmp_path,
            check=False,
            capture_output=True,
            text=True,
        )

    for p in (baseline, candidate):
        p.write_text(json.dumps(run()), encoding="utf-8")
    assert execute().returncode == 0
    result = execute("--max-mean-words", "14.99", "--json")
    assert result.returncode == 1 and not json.loads(result.stdout)["passed"]
    candidate.write_text('{"rows":[],"rows":[]}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_run(candidate)
    result = execute()
    assert result.returncode == 2 and "duplicate JSON key" in result.stderr
    candidate.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite"):
        load_run(candidate)
