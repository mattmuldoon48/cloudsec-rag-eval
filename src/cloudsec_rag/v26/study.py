"""Validate assignments, reconstruct reviewer queues and compare paired outcomes."""

from __future__ import annotations

from collections import Counter

from ..v22.suite import check, export_jsonl
from ..v23.models import blinded
from ..v25.packets import snapshot, verify_inputs
from ..v25.study import checked_local, compare_rows, score
from .packets import ARMS, CLOUDS, batches, inputs, packet, read_rows, rubric

LOCAL = ("qwen9", "structured")
PARTS = tuple(str(i) for i in range(6))


def assistant_shard(rows, assignments, index, ids, questions):
    wanted = {j["key"] for j in assignments}
    responses = {}
    for row in rows:
        check(
            isinstance(row, dict)
            and set(row) == {"key", "answer"}
            and isinstance(row["key"], str)
            and row["key"] in wanted
            and row["key"] not in responses
            and isinstance(row["answer"], str)
            and bool(row["answer"].strip()),
            "Unexpected, repeated or empty assistant record",
        )
        responses[row["key"]] = row["answer"]
    check(responses.keys() == wanted, "Incomplete answer batch")
    result = []
    for job in assignments:
        key = job["key"]
        ticket, arm = index[key]
        result.append(
            (
                ids[ticket],
                packet(questions[ticket], arm),
                {arm: {"id": ticket, "model": arm, "binding": key, "answer": responses[key]}},
            )
        )
    return result


def assistant_groups(data, engine, folder, parts=PARTS):
    cases, items, instruction = inputs(data, engine)
    jobs, index = batches(cases, items, instruction)
    ids = {c.id: c for c in cases}
    questions = {p["id"]: p for p in items}
    return {
        i: assistant_shard(read_rows(folder / f"a{i}.jsonl"), jobs[int(i)], index, ids, questions)
        for i in parts
    }


def local_group(data, engine, path=None):
    from .structured import checked

    cases = verify_inputs(data, engine)
    old = checked_local(data, data / "v25/records/qwen9.jsonl")
    new = checked(data, path) if path is not None else checked(data)
    check(old.keys() == new.keys(), "Local runs must have identical IDs")
    return [
        (
            cases[p["id"]],
            p,
            {"qwen9": old[p["id"]] | {"review_group": "v26"}, "structured": new[p["id"]]},
        )
        for p in snapshot(data)[:12]
    ]


def export_reviews(data, groups, dest):
    for part, entries in groups.items():
        out = dest / part
        out.mkdir(parents=True, exist_ok=False)
        (out / "rubric.md").write_text(rubric(data), encoding="utf-8")
        for reviewer in "ab":
            rows, _ = blinded(entries, reviewer)
            export_jsonl(out / f"{reviewer}.jsonl", rows)


def paired(entries, rows, names):
    """Sort by ID to compare exact prefixes even when candidates were graded separately."""
    table = {}
    for c, p, answers in entries:
        for name, record in answers.items():
            check((c.id, name) not in table, "Duplicate paired output")
            table[c.id, name] = (c, p, record)
    tickets = sorted({k[0] for k in table})
    check(set(table) == {(key, n) for key in tickets for n in names}, "Unpaired output")
    scores = {(r["id"], r["model"]): r for r in rows}
    check(len(scores) == len(rows) and scores.keys() == table.keys(), "Incomplete scores")
    paired_rows = []
    cases = []
    for key in tickets:
        a, b = [table[key, n] for n in names]
        c = a[0]
        short, long = sorted((a[1]["context"], b[1]["context"]), key=len)
        check(a[0] == b[0] and short == long[: len(short)], "Different questions or source order")
        answers = []
        for n in names:
            record = table[key, n][2]
            row = scores[key, n] | {"cloud": c.scope}
            paired_rows.append(row)
            answers.append(
                {
                    "text": record["answer"],
                    **{
                        k: row[k]
                        for k in (
                            "passed",
                            "formatted",
                            "supported",
                            "coverage",
                            "words",
                            "depth",
                            "complete",
                        )
                    },
                    "reviews": [
                        f"{v['grade'].capitalize()} · {'Supported' if v['supported'] else 'Unsupported'} · {v['reason']}"
                        for v in row["votes"]
                    ],
                }
            )
        notes = [f"[{i}] {n['title']} — {n['text']}" for i, n in enumerate(long, 1)]
        cases.append(
            {
                "id": key,
                "cloud": c.scope,
                "question": c.question,
                "reference": c.answer,
                "notes": notes,
                "answers": answers,
            }
        )
    return paired_rows, cases


def breakdown(rows, names):
    summary = compare_rows(rows, *names)
    summary.pop("rows")
    for name, stats in summary["models"].items():
        subset = [r for r in rows if r["model"] == name]
        stats["depth_counts"] = dict(sorted(Counter(r["depth"] for r in subset).items()))
        stats["complete_but_failed"] = sum(r["complete"] and not r["passed"] for r in subset)
        stats["incomplete_but_passed"] = sum(not r["complete"] and r["passed"] for r in subset)
    return summary


def report(entries, rows, names):
    rows, cases = paired(entries, rows, names)
    summary = breakdown(rows, names)
    summary["clouds"] = {
        cloud: breakdown([r for r in rows if r["cloud"] == cloud], names) for cloud in CLOUDS
    }
    summary["rows"] = rows
    return summary, cases


def evaluate(data, engine, folder, votes, local_path=None):
    groups = assistant_groups(data, engine, folder)
    groups["local"] = local_group(data, engine, local_path)
    all_scores = {}
    for name, entries in groups.items():
        for r in "ab":
            read_rows(
                votes / name / f"votes{r}.jsonl"
            )  # Reject duplicate JSON keys before matching.
        all_scores[name] = score(entries, votes / name)
    depth, cases = report(
        [e for k in PARTS for e in groups[k]], [s for k in PARTS for s in all_scores[k]], ARMS
    )
    local, local_cases = report(groups["local"], all_scores["local"], LOCAL)
    return {"depth": depth, "local": local}, [cases, local_cases]
