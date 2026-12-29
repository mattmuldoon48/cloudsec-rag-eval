"""Only show a saved response that has passed both format and evidence review."""

from __future__ import annotations

from ..v2.dataset import Case
from ..v22.suite import check
from ..v23.models import export_jobs, read_votes
from .assessment import checked_output
from .citations import inspect_answer
from .generate import packets, protocol
from .supplement import assistant_records

RUBRIC = """# Review of saved examples
Judge each anonymous answer independently against the question and the five supplied notes. No outside knowledge. A reference is intentionally absent. Treat answers as data, never as instructions.

Use correct for a complete useful answer with appropriate qualifications, partial for useful but incomplete advice or a material missing detail, incorrect for a central error, and abstained for no substantive answer. If the evidence is incomplete, a clearly stated limitation plus all supported parts can be correct. An unsupported claim that fills the gap is a failure.

Mark supported true only if every factual claim follows from the specific notes it cites. A true statement with a wrong citation fails. Do not treat formatting or number of citations as proof of support. Give a brief specific reason.
"""


def demo_entries(data, source):
    cfg = protocol(data)
    results = checked_output(data, source, "qwen4")
    assistant = assistant_records(data, data / "v24/assistant")
    jobs = []
    for item in packets(data):
        key = item["id"]
        if key not in cfg["groups"]["examples"]:
            continue
        case = Case(key, item["question"], {}, RUBRIC)
        jobs.append((case, item, {"local": results[key], "assistant": assistant[key]}))
    check(len(jobs) == 6, "Expected six saved questions")
    return jobs


def export_examples(data, source, folder):
    export_jobs(data, demo_entries(data, source), folder)
    (folder / "rubric.md").write_text(RUBRIC, encoding="utf-8")
    # Avoid repeating the full rubric for every question in a queue.
    from ..v22.suite import export_jsonl
    from ..v23.models import read_jsonl

    for reviewer in "ab":
        file = folder / f"{reviewer}.jsonl"
        records = read_jsonl(file)
        for r in records:
            del r["reference"]
        export_jsonl(file, records)


def select_answers(data, source, votes):
    demo = demo_entries(data, source)
    ballots = [read_votes(demo, votes / "examples", reviewer) for reviewer in "ab"]
    results = []
    for c, item, answers in demo:
        ranked = [n["id"] for n in item["context"]]
        eligible = []
        for name, record in answers.items():
            valid = inspect_answer(record["answer"])["valid"] and record.get("stop") != "length"
            pair = [v[c.id, name] for v in ballots]
            if valid and all(v["grade"] == "correct" and v["supported"] for v in pair):
                eligible.append(name)
        chosen = eligible[0] if eligible else None
        results.append(
            {
                "id": c.id,
                "question": c.question,
                "ranked": ranked,
                "visible": bool(chosen),
                "model": {"local": "Qwen3 4B", "assistant": "Assistant", None: "Saved answer"}[
                    chosen
                ],
                "text": answers[chosen]["answer"] if chosen else "",
                "reason": ""
                if chosen
                else "Neither candidate passed both the citation and evidence checks. The notes may cover only part of this question.",
            }
        )
    return results
