"""Offline regression checks for V2 ranking, scoring, and candidate review."""

import json
from dataclasses import replace
from math import log2

import numpy as np
import pytest

from cloudsec_rag.v2 import rank
from cloudsec_rag.v2.benchmark import evaluate, score, summarize, write_candidates
from cloudsec_rag.v2.dataset import Case, Dataset, Note


@pytest.fixture
def data():
    terms = ["backup", "invoice", "log", "vault"]
    notes = [
        Note(f"aws_{t}", t, f"{t} schedules", f"https://docs.aws.amazon.com/{t}") for t in terms
    ]
    cases = [Case(n.id, n.title, {n.id: n.text}, n.text) for n in notes]
    pair = {n.id: n.text for n in notes[:2]}
    cases += [
        Case("both", "backup invoice", pair, "Review both schedules"),
        Case("reverse", "invoice backup", dict(reversed(pair.items())), "Review both"),
    ]
    return Dataset(notes, cases)


def test_partial_hit_and_discounted_gain(data):
    case = data.cases[-1]
    row = ["aws_vault", "aws_invoice", "aws_backup"]
    assert score(case, row, 1) == (0, False, 0)
    recall, complete, ndcg = score(case, row, 2)
    assert recall == 0.5 and not complete
    assert ndcg == pytest.approx((1 / log2(3)) / (1 + 1 / log2(3)))
    assert score(case, row, 3)[:2] == (1, True)
    assert score(case, row[1:], 1) == (0.5, False, 1)
    with pytest.raises(ValueError):
        score(case, ["aws_vault", "aws_vault"], 2)


def test_query_macro_average_and_coverage(data):
    sample = Dataset(data.notes, [data.cases[0], data.cases[-1]])
    rows = summarize(sample, {"demo": [["aws_backup"], ["aws_invoice"]]}, [1])
    by_group = {row["group"]: row for row in rows}
    assert by_group["all"]["recall"] == 0.75
    assert by_group["all"]["complete"] == 1
    assert by_group["need_2"]["count"] == 1
    assert by_group["need_2"]["complete"] == 0


@pytest.mark.parametrize("ks", [(), (0,), (5,), (True,), (1.0,)])
def test_invalid_cutoffs(data, ks):
    with pytest.raises(ValueError):
        evaluate(data, ks)


def test_grouped_out_of_fold_results_are_reproducible(data):
    report = evaluate(data, (3, 1, 3))
    assert report == evaluate(data, (1, 3))
    assert report["cutoffs"] == [1, 3]
    assigned = {}
    for row in report["results"]:
        group = frozenset(row["evidence"])
        assert assigned.setdefault(group, row["fold"]) == row["fold"]
        assert len(set(row["rankings"]["learned"])) == 3
    assert set(assigned.values()) == set(range(5))
    with pytest.raises(ValueError, match="distinct evidence"):
        rank.fold_ids(data, 6)


def test_reference_edits_do_not_change_lexical_scores(data, monkeypatch):
    calls = []
    original = rank.lexical_scores

    def capture(texts, queries):
        scores = original(texts, queries)
        calls.append(scores)
        return scores

    monkeypatch.setattr(rank, "lexical_scores", capture)
    edited = replace(data, cases=[replace(c, answer="vault " * 8 + "invoice") for c in data.cases])
    assert rank.rankings(data, 4, False) == rank.rankings(edited, 4, False)
    for key in ("bm25", "word", "char", "rrf"):
        np.testing.assert_array_equal(calls[0][key], calls[1][key])


def test_fusion_ties_and_unmatched_terms():
    fused = rank.lexical_scores(["audit", "audit", "vault"], ["audit", "zzz"])["rrf"]
    np.testing.assert_allclose(fused, [[3 / 61, 3 / 61, 0], [0, 0, 0]])


def test_candidates_keep_only_unlisted_bm25_hits_for_review(data, tmp_path):
    # Only "invoice" is an unlisted positive-score match. Zero-score filler is excluded.
    data.cases[0] = replace(data.cases[0], question="backup invoice")
    report = evaluate(data, (3,), supervised=False)
    path = tmp_path / "review.jsonl"
    write_candidates(report, path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    with pytest.raises(FileExistsError):
        write_candidates(report, path)
    expected = [("aws_backup", "aws_invoice")]
    assert [(r["question_id"], r["candidate_id"]) for r in rows] == expected
    for row in rows:
        assert row["relevant"] is None and row["fold"] is None
        assert row["candidate_id"] not in row["positive_spans"]
        assert row["candidate_text"] == report["notes"][row["candidate_id"]]["text"]


def test_separate_challenge_excludes_group_and_never_trains_on_new_labels(data, monkeypatch):
    challenge = Dataset(data.notes, [replace(data.cases[-1], id="ticket", question="new invoice")])
    real_fit = rank._fit_predict
    seen = []

    def capture(train, labels, test):
        seen.append(labels.copy())
        return real_fit(train, labels, test)

    monkeypatch.setattr(rank, "_fit_predict", capture)
    result = evaluate(challenge, (2,), development=data)
    assert result["training"]["questions"] == 4
    assert result["results"][0]["fold"] is None
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], np.eye(4, dtype=bool))
    assert result["split"] == "challenge"
    with pytest.raises(ValueError, match="also occurs"):
        evaluate(
            replace(challenge, cases=[replace(challenge.cases[0], question="BACKUP?")]),
            (2,),
            development=data,
        )
    with pytest.raises(ValueError, match="identical notes"):
        evaluate(replace(challenge, notes=list(reversed(data.notes))), (2,), development=data)
    with pytest.raises(ValueError, match="No training"):
        evaluate(challenge, (2,), development=replace(data, cases=data.cases[-2:]))


def test_report_keeps_untrusted_text_in_data(data):
    from cloudsec_rag.v2.benchmark import render_html

    attack = "</script><h1>example</h1>"
    edited = replace(data, cases=[replace(data.cases[0], answer=attack)])
    markup = render_html(evaluate(edited, (1,), supervised=False))
    assert attack not in markup
    payload = markup.split('id="raw">', 1)[1].split("</script>", 1)[0]
    assert json.loads(payload)[0]["results"][0]["answer"] == attack
