"""Rebuild the benchmark and ensure every result remains tied to its evidence."""

from collections import Counter
from pathlib import Path

import pytest

from cloudsec_rag.v23.engine import Engine
from cloudsec_rag.v23.models import read_votes
from cloudsec_rag.v26 import packets, study

DATA = Path(__file__).resolve().parents[1] / "data"
ANS = DATA / "v26/answers"
VOTES = DATA / "v26/reviews"


@pytest.fixture(scope="module")
def engine():
    return Engine(DATA)


@pytest.fixture(scope="module")
def frozen(engine):
    return packets.inputs(DATA, engine)


def test_question_exclusions_and_assignments(frozen):
    cases, items, instruction = frozen
    jobs, lookup = packets.batches(*frozen)
    ids = {c.id: c for c in cases}
    assert len(ids) == len(items) == 108 and len(lookup) == 216
    assert Counter(p["depth"] for p in items) == {5: 25, 8: 21, 10: 10, 15: 52}
    assert len(jobs) == 6
    assert set(lookup.values()) == {(c.id, arm) for c in cases for arm in packets.ARMS}
    seen = set()
    for group in jobs:
        assert len(group) == len({lookup[j["key"]][0] for j in group}) == 36
        mix = Counter((ids[lookup[j["key"]][0]].scope, lookup[j["key"]][1]) for j in group)
        assert mix == {(c, a): 6 for c in packets.CLOUDS for a in packets.ARMS}
        for j in group:
            assert set(j) == {"key", "input"} and j["key"] not in seen
            seen.add(j["key"])
            key, _arm = lookup[j["key"]]
            assert j["input"].endswith("\n\nQuestion\n" + ids[key].question)
            assert key not in j["input"] and ids[key].answer not in j["input"]
            assert j["input"].startswith("Notes\n[1] ")
    assert "supplied notes" in instruction


@pytest.mark.parametrize("mode", ["empty", "stale", "duplicate", "missing", "extra", "malformed"])
def test_incomplete_or_changed_answers_rejected(frozen, mode):
    cases, items, _ = frozen
    jobs, lookup = packets.batches(*frozen)
    rows = packets.read_rows(ANS / "a0.jsonl")
    if mode == "empty":
        rows[0]["answer"] = "   "
    if mode == "stale":
        rows[0]["key"] = jobs[1][0]["key"]
    if mode == "duplicate":
        rows[-1] = rows[0]
    if mode == "missing":
        rows.pop()
    if mode == "extra":
        rows[0]["label"] = True
    if mode == "malformed":
        rows[0] = None
    with pytest.raises(ValueError):
        study.assistant_shard(
            rows, jobs[0], lookup, {c.id: c for c in cases}, {i["id"]: i for i in items}
        )


def test_duplicate_json_keys_are_rejected(tmp_path):
    path = tmp_path / "jobs.jsonl"
    path.write_text('{"key":"x","key":"y"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        packets.read_rows(path)


def test_votes_match_every_export_and_changed_answer_invalidates_them(engine, tmp_path):
    groups = study.assistant_groups(DATA, engine, ANS)
    groups["local"] = study.local_group(DATA, engine)
    study.export_reviews(DATA, groups, tmp_path)
    for part, entries in groups.items():
        for r in "ab":
            ballots = packets.read_rows(VOTES / part / f"votes{r}.jsonl")
            jobs = packets.read_rows(tmp_path / part / f"{r}.jsonl")
            assert all(set(j) == {"question", "notes", "reference", "answers"} for j in jobs)
            assert all(set(a) == {"text", "tag"} for j in jobs for a in j["answers"])
            assert len(ballots) == (24 if part == "local" else 36)
            assert {v["tag"] for v in ballots} == {a["tag"] for j in jobs for a in j["answers"]}
            assert len(read_votes(entries, VOTES / part, r)) == len(ballots)
    changed = groups["0"]
    next(iter(changed[0][2].values()))["answer"] += " extra text"
    with pytest.raises(ValueError, match="stale"):
        read_votes(changed, VOTES / "0", "a")


def test_checked_in_dashboard_and_report(engine):
    from cloudsec_rag.v26 import web

    report, groups = study.evaluate(DATA, engine, ANS, VOTES)
    depth = report["depth"]
    assert [r["passed"] for r in depth["models"].values()] == [99, 100]
    assert depth["gained"] == ["challenge_aws_012"] and not depth["lost"]
    assert depth["same_depth"] == 10 and not depth["same_depth_changes"]
    assert depth["exact_p"] == 1.0
    assert [len(g) for g in groups] == [108, 12]
    local = report["local"]
    assert [r["passed"] for r in local["models"].values()] == [1, 5]
    assert [r["formatted"] for r in local["models"].values()] == [5, 12]
    assert local["models"]["structured"]["format_passed_quality_failed"] == 7
    assert len(local["gained"]) == 4 and local["lost"] == []
    assert local["exact_p"] == 0.125
    for spec, cases in zip(report.values(), groups, strict=True):
        assert len(spec["rows"]) == 2 * len(cases)
        assert all(len(a["reviews"]) == 2 for c in cases for a in c["answers"])
        assert all(len(c["notes"]) == max(a["depth"] for a in c["answers"]) for c in cases)
        for i, (key, stats) in enumerate(spec["models"].items()):
            for metric in ("passed", "supported", "formatted", "coverage", "complete"):
                assert stats[metric] == sum(c["answers"][i][metric] for c in cases)
                assert stats[metric] == sum(
                    m["models"][key][metric] for m in spec["clouds"].values()
                )
    body = web.payload(DATA, engine, "offline")
    assert body["live"] is None and body["mode"] == "offline"
    assert [g["cases"] for g in body["v26"]["groups"]] == groups
    doc = web.html(body | {"test": "</script><script>alert(1)</script>"})
    assert "V2.6" in doc and "</script><script>alert(1)" not in doc
    with pytest.raises(ValueError, match="Static exports"):
        web.html(body | {"live": {"model": "unexpected"}})
