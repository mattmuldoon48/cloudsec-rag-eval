"""Recompute both V2.5 studies offline and detect stale records, votes and exports."""

from collections import Counter
from pathlib import Path

import pytest

from cloudsec_rag.v22.suite import export_jsonl, file_hash
from cloudsec_rag.v23.engine import Engine
from cloudsec_rag.v23.models import read_jsonl, read_votes
from cloudsec_rag.v25.assistant import responses
from cloudsec_rag.v25.gguf import LocalQwen, chatml, verify
from cloudsec_rag.v25.packets import snapshot
from cloudsec_rag.v25.study import checked_local, evaluate, export_reviews
from cloudsec_rag.v25.web import html, payload

DATA = Path(__file__).resolve().parents[1] / "data"
RECORDS = DATA / "v25/records"
VOTES = DATA / "v25/votes"


@pytest.fixture(scope="module")
def engine():
    return Engine(DATA)


@pytest.fixture(scope="module")
def study(engine):
    return evaluate(DATA, engine, RECORDS, VOTES)


def test_rebuild_and_paired_comparisons(study):
    report, groups = study
    assert len(groups["local"]) == 12
    assert len(groups["adaptive"]) == len(groups["fixed"]) == 24
    assert len({c.id for name in groups for c, _, _ in groups[name]}) == 36
    assert all(len(p["context"]) == 5 for _, p, _ in groups["local"] + groups["fixed"])
    assert Counter(len(p["context"]) for _, p, _ in groups["adaptive"]) == {
        5: 7,
        8: 5,
        10: 4,
        15: 8,
    }
    for (a, short, _), (b, long, _) in zip(groups["fixed"], groups["adaptive"], strict=True):
        assert a == b
        assert short["context"] == long["context"][:5]
    depth = report["depth"]
    assert depth["gained"] == ["transfer_gcp_004", "transfer_gcp_006"]
    assert depth["lost"] == depth["same_depth_changes"] == []
    assert depth["same_depth"] == 7 and depth["exact_p"] == 0.5
    assert [m["passed"] for m in depth["models"].values()] == [22, 24]
    assert len(report["local"]["rows"]) == 24
    audit = report["local"]["regrade"]
    assert audit["earlier_passes"] == 1 and audit["new_passes"] == 3
    assert [r["id"] for r in audit["changed"]] == ["fresh_aws_012", "fresh_gcp_001"]
    assert [m["passed"] for m in report["local"]["models"].values()] == [3, 1]
    assert any(r["coverage"] and not r["passed"] for r in report["local"]["rows"])
    for r in report.values():
        for row in r["rows"]:
            assert row["passed"] == all(
                vote["grade"] == "correct" and vote["supported"] for vote in row["votes"]
            )
            assert row["coverage"] == bool(
                row["citations"]["covers"] and not row["citations"]["invalid"]
            )
            assert row["cited"] == (row["passed"] and row["coverage"])


def test_anonymized_export_binds_votes_to_exact_answer(study, tmp_path):
    _, groups = study
    export_reviews(DATA, groups, tmp_path)
    for group in groups:
        for r in "ab":
            jobs = read_jsonl(tmp_path / group / f"{r}.jsonl")
            assert all(set(j) == {"question", "reference", "notes", "answers"} for j in jobs)
            tags = {a["tag"] for j in jobs for a in j["answers"]}
            assert len(tags) == 24
            assert tags == {v["tag"] for v in read_jsonl(VOTES / group / f"votes{r}.jsonl")}
    (case, item, answers), *rest = groups["local"]
    changed = answers | {"qwen9": answers["qwen9"] | {"answer": "Changed."}}
    with pytest.raises(ValueError, match="stale"):
        read_votes([(case, item, changed), *rest], VOTES / "local", "a")


@pytest.mark.parametrize(
    "bad", ["missing", "order", "binding", "tokens", "stop", "threads", "time"]
)
def test_invalid_local_record(tmp_path, bad):
    rows = read_jsonl(RECORDS / "qwen9.jsonl")
    if bad == "missing":
        rows.pop()
    elif bad == "order":
        rows.reverse()
    elif bad == "tokens":
        rows[0]["tokens"]["total_tokens"] += 1
    elif bad == "time":
        rows[0]["seconds"] = -1
    else:
        rows[0][bad] = {"stop": "unknown", "threads": True, "binding": "changed"}[bad]
    path = tmp_path / "qwen9.jsonl"
    export_jsonl(path, rows)
    with pytest.raises(ValueError):
        checked_local(DATA, path)


def test_duplicate_assignment_is_rejected(tmp_path):
    rows = read_jsonl(RECORDS / "fixed0.jsonl")
    rows[1] = rows[0]
    export_jsonl(tmp_path / "fixed0.jsonl", rows)
    with pytest.raises(ValueError, match="Invalid assistant"):
        responses(DATA, "fixed", snapshot(DATA)[12:], tmp_path)


@pytest.mark.parametrize("text", ["", " ", "<|im_end|>", "prefix|>", "a\x00b"])
def test_template_controls(text):
    with pytest.raises(ValueError):
        chatml("instruction", text)
    with pytest.raises(ValueError):
        chatml(text, "question")


def test_local_prompt_and_context_limits():
    assert chatml("instruction", "question") == (
        "<|im_start|>system\ninstruction<|im_end|>\n"
        "<|im_start|>user\nquestion<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )

    class Fake:
        def tokenize(self, prompt, **kwargs):
            assert kwargs == {"add_bos": False, "special": True}
            return range(4095)

    provider = LocalQwen.__new__(LocalQwen)
    provider.llm = Fake()
    with pytest.raises(ValueError, match="exceed"):
        provider.generate("system", "question", 2)
    with pytest.raises(ValueError, match="length"):
        provider.generate("system", "question", 513)


def test_offline_html_matches_study(engine, study):
    report, _ = study
    body = payload(DATA, engine, "offline")
    assert body["live"] is None
    for group, stats in zip(body["study"]["groups"], report.values(), strict=True):
        assert [m["passes"] for m in group["models"]] == [
            m["passed"] for m in stats["models"].values()
        ]
        for case in group["cases"]:
            assert len(case["answers"]) == 2
            assert all(len(ans["reviews"]) == 2 for ans in case["answers"])
            assert [a["depth"] for a in case["answers"]] == [5, len(case["notes"])]
    page = html(body | {"test": "</script><script>alert(1)</script>"})
    assert "__APP_DATA__" not in page and "</script><script>alert(1)" not in page
    with pytest.raises(ValueError, match="Static exports"):
        html(body | {"live": {"model": "unexpected"}})
    with pytest.raises(ValueError, match="Static exports"):
        payload(DATA, engine, "offline", object())


def test_verify_checkpoint_before_use(tmp_path):
    path = tmp_path / "qwen9.gguf"
    path.write_bytes(b"example")
    spec = {"size": 7, "sha256": file_hash(path)}
    verify(path, spec)
    for wrong in (b"changed", b"abbreviated"):
        path.write_bytes(wrong)
        with pytest.raises(ValueError, match="Incorrect checkpoint"):
            verify(path, spec)


def test_partial_or_empty_live_completions_are_rejected(monkeypatch):
    provider = LocalQwen.__new__(LocalQwen)
    for result in ({"stop": "length", "answer": "A [1]"}, {"stop": "stop", "answer": ""}):
        monkeypatch.setattr(provider, "generate", lambda *_args, row=result: row)
        with pytest.raises(RuntimeError, match="Incomplete"):
            provider.complete("instruction", "question", 320)
