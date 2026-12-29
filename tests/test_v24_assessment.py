"""Exercise review binding, paired comparisons and display rules on synthetic answers."""

import pytest

from cloudsec_rag.v2.dataset import Case
from cloudsec_rag.v22.suite import export_jsonl
from cloudsec_rag.v23.models import blinded, read_jsonl
from cloudsec_rag.v24 import assessment, examples
from cloudsec_rag.v24.assessment import assess, paired_exact


def entry(key, names=("previous", "revised", "assistant")):
    case = Case(key, "Which color?", {"blue": "Color"}, "Blue.")
    notes = [
        {"id": color, "title": "Color", "text": color}
        for color in ("red", "blue", "green", "yellow", "pink")
    ]
    answers = {name: {"model": name, "answer": "Blue [2].", "stop": "stop"} for name in names}
    return case, {"id": key, "question": case.question, "context": notes}, answers


def write_votes(folder, entries, second=None):
    folder.mkdir()
    for reviewer in "ab":
        _, keys = blinded(entries, reviewer)
        votes = []
        for tag, key in keys.items():
            vote = {"tag": tag, "grade": "correct", "supported": True, "reason": "Test vote."}
            if reviewer == "b" and second:
                vote.update(second.get(key, {}))
            votes.append(vote)
        export_jsonl(folder / f"votes{reviewer}.jsonl", votes[::-1])


def test_partial_output_must_be_a_valid_prefix(tmp_path, monkeypatch):
    jobs = [({"id": k}, "prompt", f"binding-{k}") for k in ("first", "second")]
    monkeypatch.setattr(assessment, "protocol", lambda data: {"max_tokens": 10})
    monkeypatch.setattr(assessment, "plan", lambda data, name: jobs)
    row = {
        "id": "first",
        "binding": "binding-first",
        "model": "qwen4",
        "answer": "Blue [2].",
        "stop": "stop",
        "seconds": 1.0,
        "runtime": "fixture",
        "threads": 1,
        "tokens": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
    }
    path = tmp_path / "qwen4.jsonl"
    export_jsonl(path, [row])
    args = tmp_path, tmp_path, "qwen4"
    assert assessment.checked_output(*args, partial=True) == {"first": row}
    with pytest.raises(ValueError, match="count mismatch"):
        assessment.checked_output(*args)
    export_jsonl(path, [dict(row, id="second", binding="binding-second")])
    with pytest.raises(ValueError, match="binding"):
        assessment.checked_output(*args, partial=True)
    row["tokens"]["total_tokens"] += 1
    export_jsonl(path, [row])
    with pytest.raises(ValueError, match="token accounting"):
        assessment.checked_output(*args, partial=True)


@pytest.mark.parametrize("wins, losses, p", [(0, 0, 1), (2, 2, 1), (5, 0, 1 / 16), (1, 6, 1 / 8)])
def test_exact_two_sided_probability(wins, losses, p):
    assert paired_exact(wins, losses) == paired_exact(losses, wins) == p


def test_equal_scores_still_report_gains_and_losses(tmp_path):
    entries = [entry(k) for k in ("lost", "both", "gained", "neither")]
    write_votes(
        tmp_path / "paired",
        entries,
        {
            ("lost", "revised"): {"supported": False},
            ("gained", "previous"): {"grade": "partial"},
            ("neither", "previous"): {"grade": "incorrect"},
            ("neither", "revised"): {"grade": "incorrect"},
        },
    )
    report, runs = assess(entries, "paired", tmp_path, "demo")
    assert [r["method"] for r in runs] == ["previous", "revised"]
    assert report["answers"] == 12
    assert report["grade_agreement"] == 9
    assert report["supported_agreement"] == 11
    pair = report["paired"]
    assert pair["delta"]["answer_correct"] == 0 and pair["exact_p"] == 1
    assert pair["answer_gained"] == ["gained"]
    assert pair["answer_lost"] == ["lost"]
    assert pair["gained"] == pair["lost"] == []
    assert not pair["passed"]


def test_format_review_and_required_note_coverage_are_separate(tmp_path):
    entries = [entry(k, ("qwen15", "qwen4", "assistant")) for k in ("wrong", "line", "cap", "fail")]
    entries[0][2]["qwen4"]["answer"] = "Blue [1]."
    entries[1][2]["qwen4"]["answer"] = "Blue [2].\nBlue."
    entries[2][2]["qwen4"]["stop"] = "length"
    write_votes(tmp_path / "transfer", entries, {("fail", "qwen4"): {"grade": "partial"}})
    report, runs = assess(entries, "transfer", tmp_path, "demo")
    assert [r["method"] for r in runs] == ["qwen15", "qwen4"]
    assert report["paired"]["answer_lost"] == ["fail"]
    rows = {r["id"]: r for r in report["results"] if r["model"] == "qwen4"}
    assert rows["wrong"]["formatted"] and rows["wrong"]["complete_context"]
    assert rows["wrong"]["citations"] == {"cited": ["red"], "invalid": [], "covers": False}
    assert not rows["wrong"]["both_correct_supported_and_cited"]
    assert rows["line"]["both_correct_supported_and_cited"] and not rows["line"]["formatted"]
    assert rows["cap"]["format"]["valid"] and not rows["cap"]["formatted"]
    assert rows["fail"]["formatted_but_failed"]
    assert report["models"]["qwen4"]["passed_with_all_checks"] == 0
    assert report["models"]["assistant"]["passed_with_all_checks"] == 4
    assert report["models"]["assistant"]["capped"] is None


@pytest.mark.parametrize("problem", ["stale", "duplicate", "missing", "invalid"])
def test_bad_reviews_stop_scoring(tmp_path, problem):
    entries = [entry("ticket")]
    write_votes(tmp_path / "paired", entries)
    path = tmp_path / "paired/votesb.jsonl"
    votes = read_jsonl(path)
    if problem == "stale":
        entries[0][2]["previous"]["answer"] = "Changed after review [2]."
    elif problem == "duplicate":
        votes[-1] = votes[0]
    elif problem == "missing":
        votes.pop()
    else:
        votes[0]["supported"] = 1
    export_jsonl(path, votes)
    with pytest.raises(ValueError, match=f"(?i){problem}"):
        assess(entries, "paired", tmp_path, "demo")


def test_select_answers_prefers_approved_local_then_assistant_or_withholds(tmp_path, monkeypatch):
    entries = [entry(k, ("local", "assistant")) for k in ("both", "fallback", "cap", "hidden")]
    monkeypatch.setattr(examples, "demo_entries", lambda data, source: entries)
    for _, _, answers in entries:
        answers["assistant"]["answer"] = "The color is blue [2]."
    entries[2][2]["local"]["stop"] = "length"
    entries[3][2]["assistant"]["answer"] = "Blue."
    write_votes(
        tmp_path / "examples",
        entries,
        {("fallback", "local"): {"supported": False}, ("hidden", "local"): {"grade": "partial"}},
    )
    local, fallback, capped, hidden = examples.select_answers(tmp_path, tmp_path, tmp_path)
    assert local["visible"] and local["model"] == "Qwen3 4B" and local["text"] == "Blue [2]."
    assert local["ranked"][1] == "blue"
    for row in (fallback, capped):
        assert row["visible"] and row["model"] == "Assistant"
        assert row["text"] == "The color is blue [2]."
    assert not hidden["visible"] and not hidden["text"] and hidden["reason"]
