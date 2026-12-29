"""Verify the paired design, bind votes to outputs and reproduce both comparisons."""

from __future__ import annotations

from math import comb, isfinite
from pathlib import Path

from ..v22.assessment import citation_stats
from ..v22.suite import check, file_hash, packet
from ..v23.engine import Engine
from ..v23.gate import SCHEMA, compare
from ..v23.models import evaluate as evaluate_previous
from ..v23.models import read_jsonl, read_votes
from ..v23.models import records as old_records
from ..v23.transfer import transfer
from .citations import inspect_answer
from .generate import packets, plan, protocol
from .supplement import assistant_records

NAMES = {
    "assistant": "Assistant · exploratory",
    "previous": "Qwen3 4B · previous prompt",
    "revised": "Qwen3 4B · revised prompt",
    "qwen15": "Qwen2.5 1.5B",
    "qwen4": "Qwen3 4B",
}
PAIRS = {"paired": ("previous", "revised"), "transfer": ("qwen15", "qwen4")}


def contexts(data, engine):
    """Rebuild both input sets from the pinned query vectors, ignoring saved reports."""
    cfg = protocol(data)
    check(file_hash(data / "v22/rubric.md") == cfg["rubric_sha256"], "Changed grading rubric")
    more, vectors = transfer(data, engine)
    notes = {n.id: vars(n) for n in engine.notes}
    items = {r["id"]: r for r in packets(data)}
    all_cases = {}
    for group, cases, vec in (
        ("paired", engine.tickets, engine.test_vectors),
        ("transfer", more, vectors),
    ):
        selected = [i for i, c in enumerate(cases) if c.id in cfg["groups"][group]]
        picked = [cases[i] for i in selected]
        check(
            len(picked) == 12 and [c.id for c in picked] == cfg["groups"][group],
            "Unrecognized ticket group",
        )
        ranks = engine.batch(picked, vec[selected], group)["5"]["rows"]
        for c, row in zip(picked, ranks, strict=True):
            parsed = packet(
                {"notes": notes},
                {"id": c.id, "question": c.question, "rankings": {"hybrid": row["ranked"]}},
            )
            check(parsed == items[c.id], "Context or question differs from retrieval")
        all_cases[group] = picked
    return items, all_cases


def checked_output(data, folder, name, *, partial=False):
    cfg = protocol(data)
    rows = read_jsonl(folder / f"{name}.jsonl")
    jobs = list(plan(data, name))
    check(
        len(rows) == len(jobs) or (partial and len(rows) < len(jobs)), "Generation count mismatch"
    )
    for r, (item, _, binding) in zip(rows, jobs):
        check(
            r["id"] == item["id"] and r["model"] == name and r["binding"] == binding,
            "Changed response binding",
        )
        usage = r["tokens"]
        check(
            isinstance(r["answer"], str)
            and r["stop"] in {"stop", "length"}
            and type(r["seconds"]) in (int, float)
            and isfinite(r["seconds"])
            and r["seconds"] > 0
            and isinstance(r["runtime"], str)
            and r["runtime"]
            and type(r["threads"]) is int
            and 0 < r["threads"] <= 128,
            "Invalid generation metadata",
        )
        check(
            all(
                type(usage[k]) is int
                for k in ("completion_tokens", "prompt_tokens", "total_tokens")
            )
            and 0 <= usage["completion_tokens"] <= cfg["max_tokens"]
            and usage["prompt_tokens"] > 0
            and usage["total_tokens"]
            == usage["prompt_tokens"] + usage["completion_tokens"]
            <= 2048,
            "Invalid token accounting",
        )
    return {r["id"]: r for r in rows}


def entries_for(data: Path, source: Path, group: str, inputs, *, partial=False):
    items, groups = inputs
    check(group in PAIRS, "Unknown comparison")
    rows4 = checked_output(data, source, "qwen4", partial=partial)
    other = (
        {
            c.id: answers["qwen4"]
            for c, _, answers in old_records(data, None, data / "v23/generation")
        }
        if group == "paired"
        else checked_output(data, source, "qwen15", partial=partial)
    )
    assistants = assistant_records(data, data / "v24/assistant")
    left, right = PAIRS[group]
    entries = []
    for c in groups[group]:
        check(c.id in other and c.id in rows4, "Unfinished cohort")
        entries.append(
            (c, items[c.id], {left: other[c.id], right: rows4[c.id], "assistant": assistants[c.id]})
        )
    return entries


def to_run(entries, key, table, group, corpus):
    rows = []
    for c, item, _ in entries:
        rows.append(
            {
                "id": c.id,
                "question": c.question,
                "required": sorted(c.evidence),
                "words": sum(
                    len(n["title"].split()) + len(n["text"].split()) for n in item["context"]
                ),
                "ranked": [n["id"] for n in item["context"]],
                "answer_correct": table[c.id, key]["both_correct_supported"],
            }
        )
    return {
        "schema": SCHEMA,
        "method": key,
        "corpus": corpus,
        "split": "v24-" + group,
        "rows": rows,
    }


def paired_exact(wins, losses):
    """Two-sided exact McNemar test on the discordant cases only."""
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def assess(entries, group, votes, corpus):
    ballots = [read_votes(entries, votes / group, r) for r in "ab"]
    table = {}
    for case, item, answers in entries:
        top = [n["id"] for n in item["context"]]
        for name, record in answers.items():
            pair = [v[case.id, name] for v in ballots]
            text = record["answer"]
            parsed = inspect_answer(text, len(top))
            refs = citation_stats({"rankings": {"hybrid": top}, "evidence": case.evidence}, text)
            passed = all(v["grade"] == "correct" and v["supported"] for v in pair)
            capped = record.get("stop") == "length" if name != "assistant" else None
            formatted = parsed["valid"] and not capped
            cited = passed and refs["covers"] and not refs["invalid"]
            table[case.id, name] = {
                "id": case.id,
                "model": name,
                "votes": pair,
                "format": parsed,
                "citations": refs,
                "complete_context": set(case.evidence) <= set(top),
                "capped": capped,
                "both_supported": all(v["supported"] for v in pair),
                "both_correct_supported": passed,
                "both_correct_supported_and_cited": cited,
                "formatted": formatted,
                "formatted_but_failed": formatted and not passed,
                "passed_with_all_checks": formatted and cited,
            }
    models = {}
    for name in entries[0][2]:
        subset = [r for r in table.values() if r["model"] == name]
        fields = [
            "both_supported",
            "both_correct_supported",
            "both_correct_supported_and_cited",
            "complete_context",
            "formatted",
            "formatted_but_failed",
            "passed_with_all_checks",
        ]
        models[name] = {
            "count": len(subset),
            **{k: sum(r[k] for r in subset) for k in fields},
            "capped": sum(r["capped"] for r in subset) if name != "assistant" else None,
        }
    graded = {"models": models, "answers": len(table), "results": list(table.values())}
    for field in ("grade", "supported"):
        graded[field + "_agreement"] = sum(
            r["votes"][0][field] == r["votes"][1][field] for r in table.values()
        )
    runs = [to_run(entries, k, table, group, corpus) for k in PAIRS[group]]
    comparison = compare(*runs, require_answers=True)
    comparison["exact_p"] = paired_exact(
        len(comparison["answer_gained"]), len(comparison["answer_lost"])
    )
    graded["paired"] = comparison
    return graded, runs


def stability(data, current):
    """Compare reviews on identical raw responses, keeping both sets of judgments."""
    folder = data / "v23/generation"
    old = evaluate_previous(old_records(data, None, folder), folder)
    previous = {r["id"]: r for r in old["results"] if r["model"] == "qwen4"}
    newer = {r["id"]: r for r in current["results"] if r["model"] == "previous"}
    check(previous.keys() == newer.keys(), "Different regrade samples")
    changed = []
    for key, r in previous.items():
        if r["both_correct_supported"] != newer[key]["both_correct_supported"]:
            changed.append(
                {
                    "id": key,
                    "earlier_passed": r["both_correct_supported"],
                    "new_passed": newer[key]["both_correct_supported"],
                    "earlier_votes": r["votes"],
                }
            )
    return {
        "earlier_passes": old["models"]["qwen4"]["both_correct_supported"],
        "new_passes": current["models"]["previous"]["both_correct_supported"],
        "changed": changed,
    }


def analyze(data, source, votes, engine: Engine):
    inputs = contexts(data, engine)
    report = {}
    runs = {}
    entries = {}
    for group in PAIRS:
        entries[group] = entries_for(data, source, group, inputs)
        report[group], runs[group] = assess(entries[group], group, votes, engine.corpus)
    report["paired"]["regrade"] = stability(data, report["paired"])
    return report, runs, entries
