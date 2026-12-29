"""Audit and summarize the frozen local comparison and the exploratory depth study."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import mean

from ..v22.assessment import citation_stats
from ..v22.suite import check, export_jsonl
from ..v23.models import blinded, read_jsonl, read_votes
from ..v24.assessment import PAIRS, analyze, checked_output, paired_exact
from ..v24.citations import inspect_answer
from .assistant import responses
from .gguf import inputs
from .packets import additional_inputs, config, snapshot, verify_inputs

LABELS = {
    "qwen4": "Qwen3 4B",
    "qwen9": "Qwen3.5 9B",
    "fixed": "Assistant · fixed 5",
    "adaptive": "Assistant · adaptive",
}
ARMS = ("local", "fixed", "adaptive")


def checked_local(data, path):
    records = read_jsonl(path)
    jobs = list(inputs(data))
    cfg = config(data)
    check(len(records) == len(jobs) == 12, "Expected all 12 Qwen3.5 generations")
    for row, (item, _, key) in zip(records, jobs, strict=True):
        check(
            row["id"] == item["id"] and row["model"] == "qwen9" and row["binding"] == key,
            "Changed model, prompt or record order",
        )
        check(
            isinstance(row["answer"], str)
            and row["stop"] in ("stop", "length")
            and type(row["seconds"]) in (float, int)
            and math.isfinite(row["seconds"])
            and row["seconds"] > 0
            and isinstance(row["runtime"], str)
            and row["runtime"]
            and type(row["threads"]) is int
            and 1 <= row["threads"] <= 128,
            "Invalid response metadata",
        )
        token = row["tokens"]
        check(
            all(
                type(token[k]) is int
                for k in ("completion_tokens", "prompt_tokens", "total_tokens")
            )
            and 0 <= token["completion_tokens"] <= cfg["max_tokens"]
            and token["prompt_tokens"] > 0
            and token["total_tokens"]
            == token["prompt_tokens"] + token["completion_tokens"]
            <= 4096,
            "Invalid token accounting",
        )
    return {r["id"]: r for r in records}


def cohorts(data, engine, folder: Path, arms=ARMS):
    cases = verify_inputs(data, engine)
    extension = additional_inputs(data, engine)
    groups = {}
    for arm in arms:
        check(arm in ARMS, "Unrecognized arm")
        if arm == "local":
            records = {
                "qwen4": checked_output(data, data / "v24/generated", "qwen4"),
                "qwen9": checked_local(data, folder / "qwen9.jsonl"),
            }
            items = snapshot(data)[:12]
        else:
            items = extension[arm]
            records = {arm: responses(data, arm, items, folder)}
        groups[arm] = [
            (cases[item["id"]], item, {k: r[item["id"]] for k, r in records.items()})
            for item in items
        ]
    return groups


def export_reviews(data, groups, out):
    for name, entries in groups.items():
        dest = out / name
        dest.mkdir(parents=True, exist_ok=False)
        rubric = (data / "v22/rubric.md").read_text(encoding="utf-8")
        if name != "local":
            rubric = rubric.replace("five numbered notes", "numbered notes").replace(
                "the five notes", "the supplied notes"
            )
        (dest / "rubric.md").write_text(rubric, encoding="utf-8")
        for reviewer in "ab":
            export_jsonl(dest / f"{reviewer}.jsonl", blinded(entries, reviewer)[0])


def score(entries, folder):
    ballots = [read_votes(entries, folder, r) for r in "ab"]
    rows = []
    for case, packet, answers in entries:
        top = [n["id"] for n in packet["context"]]
        context = {"rankings": {"hybrid": top}, "evidence": case.evidence}
        for name, record in answers.items():
            votes = [b[case.id, name] for b in ballots]
            citations = citation_stats(context, record["answer"])
            fmt = inspect_answer(record["answer"], len(top))
            passed = all(v["grade"] == "correct" and v["supported"] for v in votes)
            rows.append(
                {
                    "id": case.id,
                    "model": name,
                    "depth": len(top),
                    "words": sum(
                        len(n["title"].split()) + len(n["text"].split()) for n in packet["context"]
                    ),
                    "complete": set(case.evidence) <= set(top),
                    "passed": passed,
                    "supported": all(v["supported"] for v in votes),
                    "coverage": citations["covers"] and not citations["invalid"],
                    "cited": passed and citations["covers"] and not citations["invalid"],
                    "formatted": fmt["valid"] and record.get("stop") != "length",
                    "votes": votes,
                    "citations": citations,
                    "format": fmt,
                }
            )
    return rows


def compare_rows(rows, left, right):
    scores = {}
    sets = {}
    for k in (left, right):
        sample = [r for r in rows if r["model"] == k]
        sets[k] = {r["id"]: r for r in sample}
        check(len(sets[k]) == len(sample) > 0, "Missing or duplicate ticket")
        scores[k] = {
            "count": len(sample),
            **{
                f: sum(r[f] for r in sample)
                for f in ("complete", "passed", "supported", "cited", "coverage", "formatted")
            },
            "mean_words": mean(r["words"] for r in sample),
            "format_passed_quality_failed": sum(r["formatted"] and not r["passed"] for r in sample),
        }
    a, b = sets[left], sets[right]
    check(a.keys() == b.keys(), "Unequal ticket sets")
    wins = [k for k in a if b[k]["passed"] and not a[k]["passed"]]
    losses = [k for k in a if a[k]["passed"] and not b[k]["passed"]]
    same = [k for k in a if b[k]["depth"] == a[k]["depth"]]
    return {
        "models": scores,
        "gained": wins,
        "lost": losses,
        "same_depth": len(same),
        "same_depth_changes": sorted(set(same) & set(wins + losses)),
        "exact_p": paired_exact(len(wins), len(losses)),
        "grade_agreement": sum(r["votes"][0]["grade"] == r["votes"][1]["grade"] for r in rows),
        "support_agreement": sum(
            r["votes"][0]["supported"] == r["votes"][1]["supported"] for r in rows
        ),
        "rows": rows,
    }


def regrade(data, engine, rows):
    """Recompute earlier grades for the exact 4B responses included here."""
    prior, _, _ = analyze(data, data / "v24/generated", data / "v24/votes", engine)
    previous = {
        r["id"]: r
        for group, experiment in prior.items()
        for r in experiment["results"]
        if r["model"] == PAIRS[group][1]
    }
    sample = {r["id"]: r["passed"] for r in rows if r["model"] == "qwen4"}
    check(len(sample) == 12 and sample.keys() <= previous.keys(), "Missing V2.4 baseline")
    return {
        "earlier_passes": sum(previous[k]["both_correct_supported"] for k in sample),
        "new_passes": sum(sample.values()),
        "changed": [
            {
                "id": k,
                "earlier_passed": previous[k]["both_correct_supported"],
                "new_passed": passed,
                "earlier_votes": previous[k]["votes"],
            }
            for k, passed in sample.items()
            if previous[k]["both_correct_supported"] != passed
        ],
    }


def evaluate(data, engine, folder, votes):
    groups = cohorts(data, engine, folder)
    scored = {k: score(group, votes / k) for k, group in groups.items()}
    local = compare_rows(scored["local"], "qwen4", "qwen9")
    local["regrade"] = regrade(data, engine, scored["local"])
    return {
        "local": local,
        "depth": compare_rows(scored["fixed"] + scored["adaptive"], "fixed", "adaptive"),
    }, groups
