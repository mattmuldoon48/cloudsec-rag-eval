import copy

import pytest

from cloudsec_rag.v2.dataset import Case, Dataset, Note
from cloudsec_rag.v2.experiment import summary
from cloudsec_rag.v22.assessment import (
    aggregate,
    annotation_key,
    check_rankings,
    check_substitutes,
    citation_stats,
    evaluate_record,
    losses,
)
from cloudsec_rag.v22.generate import binding
from cloudsec_rag.v22.suite import digest


def sample():
    settings = {"max_tokens": 160}
    keys = list("abcde")
    row = {
        "id": "ticket",
        "answer": "first two",
        "rankings": {"hybrid": keys},
        "evidence": {"a": "A", "b": "B"},
    }
    packet = {
        "id": "ticket",
        "question": "Which two?",
        "context": [{"id": k, "title": k, "text": k.upper()} for k in keys],
    }
    answer = {
        "id": "ticket",
        "model": "qwen",
        "answer": "A [1] and B [2].",
        "binding": binding("qwen", packet, settings),
        "tokens": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "seconds": 0.125,
        "stop": "stop",
    }
    review = {
        "id": "ticket",
        "model": "qwen",
        "binding": annotation_key(row, packet, answer),
        "votes": [
            {"grade": "correct", "supported": True, "reason": "Both covered."} for i in range(2)
        ],
    }
    return row, packet, answer, review, settings


def test_require_two_votes_correct_and_supported():
    row, pkt, a, review, s = sample()
    result = evaluate_record(row, pkt, a, review, s)
    assert result["with_citations"] and result["grounded"]
    review["votes"][1]["supported"] = False
    r2 = evaluate_record(row, pkt, a, review, s)
    assert not r2["grounded"] and r2["full"]
    review["votes"][0]["grade"] = "incorrect"
    r3 = evaluate_record(row, pkt, a, review, s)
    assert not r3["full"] and not r3["same"] and r3["citations"]["covers"]
    stats = aggregate([{"judgments": {"qwen": r3}}], "qwen")
    assert stats["covers"] == 1
    assert stats["grounded"] == 0 and stats["p50"] == 0.125
    review["votes"].pop()
    with pytest.raises(ValueError, match="Two reviews"):
        evaluate_record(row, pkt, a, review, s)


@pytest.mark.parametrize("change", ["answer", "packet", "reference", "identity", "usage", "stop"])
def test_changed_inputs_are_rejected(change):
    r, p, a, v, s = sample()
    if change == "answer":
        a["answer"] = "new"
    elif change == "packet":
        p["context"].reverse()
    elif change == "reference":
        r["answer"] = "revised"
    elif change == "identity":
        v["id"] = "unrelated"
    elif change == "usage":
        a["tokens"]["completion_tokens"] = 8000
        v["binding"] = annotation_key(r, p, a)
    else:
        a["stop"] = "unknown"
        v["binding"] = annotation_key(r, p, a)
    with pytest.raises(ValueError):
        evaluate_record(r, p, a, v, s)


def test_citation_numbers_do_not_grant_factual_credit():
    r, p, a, v, s = sample()
    assert citation_stats(r, "[1] [1] [0] [6]") == {
        "cited": ["a"],
        "invalid": [0, 6],
        "covers": False,
    }
    a["answer"] += " [7]"
    v["binding"] = annotation_key(r, p, a)
    result = evaluate_record(r, p, a, v, s)
    assert result["grounded"] and not result["with_citations"]


def test_legacy_loss_reviewer_is_bound_to_exact_context():
    ds = Dataset(
        [Note(str(k), str(k), "Note " + str(k), "https://example.org/" + str(k)) for k in range(6)],
        [Case("ticket", "What?", {"0": "Note 0"}, "0")],
    )
    base = summary(ds, {m: [list("01234")] for m in ("hybrid", "tuned")}, "base")
    more = summary(ds, {"hybrid": [list("12345")], "tuned": [list("01234")]}, "expanded")
    check_rankings(ds, base, ["hybrid", "tuned"])
    reports = {"base": base, "expanded": more}
    (item,) = list(losses(reports))
    assert item["key"] == "ticket_hybrid"
    good = {
        "key": item["key"],
        "recovered": False,
        "binding": digest(item),
        "reason": "Missing 0.",
        "replacement_ids": [],
    }
    check_substitutes(reports, [good])
    for records in [
        [],
        [good, good],
        [good | {"binding": "old"}],
        [good | {"replacement_ids": ["0"], "recovered": True}],
    ]:
        with pytest.raises(ValueError):
            check_substitutes(reports, records)
    bad = copy.deepcopy(base)
    bad["metrics"][0]["complete"] = 0
    with pytest.raises(ValueError, match="Mismatched retrieval"):
        check_rankings(ds, bad, ["hybrid", "tuned"])
