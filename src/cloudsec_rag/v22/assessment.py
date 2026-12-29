"""Audit frozen answers, anonymous reviews and substitutions against the exact experiment."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from ..v2.benchmark import summarize
from ..v2.experiment import save
from .generate import MODELS, SYSTEM, binding
from .suite import check, digest, load, verified_packets

GRADES = ["correct", "partial", "incorrect", "abstained"]
SYSTEMS = [*MODELS, "assistant"]


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def annotation_key(ticket, packet, record):
    return digest([ticket["answer"], ticket["evidence"], packet, record])


def complete(row, method, k=5):
    return set(row["evidence"]) <= set(row["rankings"][method][:k])


def losses(reports):
    notes = reports["expanded"]["notes"]
    for old, new in zip(reports["base"]["results"], reports["expanded"]["results"], strict=True):
        check(old["id"] == new["id"], "Legacy order changed")
        for method in ["hybrid", "tuned"]:
            if complete(old, method) and not complete(new, method):
                key = new["id"] + "_" + method
                yield {
                    "key": key,
                    "question": new["question"],
                    "reference": new["answer"],
                    "missing": {
                        k: v for k, v in new["evidence"].items() if k not in new["rankings"][method]
                    },
                    "notes": [
                        {k: notes[n][k] for k in ("id", "title", "text")}
                        for n in new["rankings"][method]
                    ],
                }


def check_substitutes(reports, records):
    items = {r["key"]: r for r in losses(reports)}
    check(
        len(items) == len(records) and set(items) == {r["key"] for r in records},
        "Missing or duplicate substitution review",
    )
    for r in records:
        item = items[r["key"]]
        check(r["binding"] == digest(item), "Stale substitution review")
        check(
            isinstance(r["recovered"], bool) and bool(r["replacement_ids"]) == r["recovered"],
            "Inconsistent substitution",
        )
        check(
            set(r["replacement_ids"]) <= {n["id"] for n in item["notes"]}
            and bool(r["reason"].strip()),
            "Invalid replacement or explanation",
        )


def check_rankings(dataset, report, methods):
    check(dataset.fingerprint == report["dataset"], "Dataset mismatch")
    notes = report["notes"]
    check({n.id: vars(n) for n in dataset.notes} == notes, "Notes changed")
    ranking = {k: [] for k in methods}
    for c, row in zip(dataset.cases, report["results"], strict=True):
        check(all(row[k] == v for k, v in vars(c).items()), "Reference changed")
        check(set(row["rankings"]) == set(methods), "Mismatched methods")
        for k, order in row["rankings"].items():
            check(
                len(order) == len(set(order)) == 5 and set(order) <= set(notes), "Invalid top five"
            )
            ranking[k].append(order)
    check(summarize(dataset, ranking, [3, 5]) == report["metrics"], "Mismatched retrieval summary")


def citation_stats(row, text):
    refs = {int(n) for n in re.findall(r"\[(\d{1,5})\]", text)}
    top = row["rankings"]["hybrid"]
    in_range = [n for n in sorted(refs) if 1 <= n <= len(top)]
    ids = [top[n - 1] for n in in_range]
    return {
        "cited": ids,
        "invalid": sorted(refs - set(in_range)),
        "covers": set(row["evidence"]) <= set(ids),
    }


def evaluate_record(row, packet, answer, review, settings):
    model = answer["model"]
    check(
        answer["id"] == row["id"] == packet["id"] == review["id"] and review["model"] == model,
        "Answer identity mismatch",
    )
    expected = (
        digest([SYSTEM, packet]) if model == "assistant" else binding(model, packet, settings)
    )
    check(answer["binding"] == expected, "Model, prompt or inputs changed")
    check(review["binding"] == annotation_key(row, packet, answer), "Changed response or reference")
    if model != "assistant":
        usage = answer["tokens"]
        check(
            usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"]
            and 0 <= usage["completion_tokens"] <= settings["max_tokens"],
            "Invalid token usage",
        )
        check(
            0 < answer["seconds"] < float("inf") and answer["stop"] in {"length", "stop"},
            "Invalid generation metadata",
        )
    votes = review["votes"]
    check(
        len(votes) == 2
        and all(
            v["grade"] in GRADES and type(v["supported"]) is bool and v["reason"].strip()
            for v in votes
        ),
        "Two reviews required",
    )
    grades = [v["grade"] for v in votes]
    citations = citation_stats(row, answer["answer"])
    full = all(g == "correct" for g in grades)
    supported = all(v["supported"] for v in votes)
    return {
        "response": answer,
        "votes": votes,
        "same": grades[0] == grades[1],
        "full": full,
        "supported": supported,
        "grounded": full and supported,
        "with_citations": full and supported and citations["covers"] and not citations["invalid"],
        "citations": citations,
    }


def aggregate(rows, model):
    records = [row["judgments"][model] for row in rows]
    result = {
        k: sum(r[k] for r in records)
        for k in ("same", "full", "supported", "grounded", "with_citations")
    }
    result.update(
        {
            "n": len(rows),
            "model": model,
            "cited": sum(bool(r["citations"]["cited"]) for r in records),
            "covers": sum(r["citations"]["covers"] for r in records),
            "votes": [dict(Counter(r["votes"][i]["grade"] for r in records)) for i in range(2)],
        }
    )
    if model != "assistant":
        outputs = [r["response"] for r in records]
        times = [o["seconds"] for o in outputs]
        result.update(
            {
                "p50": round(median(times), 3),
                "p95": round(float(np.percentile(times, 95)), 3),
                "capped": sum(o["stop"] == "length" for o in outputs),
                "completion_tokens": sum(o["tokens"]["completion_tokens"] for o in outputs),
            }
        )
    return result


def evaluate(data: Path, out: Path, records: Path):
    from ..v2.dataset import Dataset
    from .suite import file_hash

    packets, settings = verified_packets(data, out)
    original, fresh, _, protocol, _ = load(data)
    result = json.loads((out / "retrieval.json").read_text(encoding="utf-8"))
    reports = result["reports"]
    depth = json.loads((out / "depth.json").read_text(encoding="utf-8"))
    check(depth["retrieval_sha256"] == file_hash(out / "retrieval.json"), "Stale depth report")
    for k, ds in [
        ("base", original),
        ("expanded", Dataset(fresh.notes, original.cases)),
        ("fresh", fresh),
    ]:
        check_rankings(ds, reports[k], protocol["methods"])
        check(depth["reports"][k]["dataset"] == ds.fingerprint, "Stale depth split")
    substitution = read_jsonl(records / "substitutions.jsonl")
    check_substitutes(reports, substitution)
    answers = read_jsonl(records / "responses.jsonl")
    votes = read_jsonl(records / "votes.jsonl")
    expected = {(r["id"], m) for r in packets for m in SYSTEMS}

    def keyed(rows):
        by_key = {(r["id"], r["model"]): r for r in rows}
        check(
            len(rows) == len(by_key) and set(by_key) == expected,
            "Missing, duplicate or orphaned evaluation",
        )
        return by_key

    answers, votes = keyed(answers), keyed(votes)
    rows = reports["fresh"]["results"]
    for row, packet in zip(rows, packets, strict=True):
        row["judgments"] = {
            m: evaluate_record(row, packet, answers[row["id"], m], votes[row["id"], m], settings)
            for m in SYSTEMS
        }
    scores = {m: aggregate(rows, m) for m in SYSTEMS}
    review = {
        "schema": "cloudsec-answers/v2.2",
        "scores": scores,
        "substitutions": substitution,
        "results": [{"id": r["id"], "judgments": r["judgments"]} for r in rows],
    }
    save(out / "reviewed.json", review)
    body = {
        "checks": result["checks"],
        "scores": scores,
        "substitutions": substitution,
        "sources": reports["fresh"]["notes"],
        "depth": depth["reports"],
        "cutoffs": depth["cutoffs"],
        "sets": {k: {"results": r["results"], "metrics": r["metrics"]} for k, r in reports.items()},
    }
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (out / "report.html").write_text(
        template.replace("__TRANSFER_DATA__", payload), encoding="utf-8"
    )
    return scores
