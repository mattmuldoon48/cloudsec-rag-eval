"""Input-only assistant queues. No reference answers, results or prior outputs."""

from __future__ import annotations

import random

from ..v22.suite import check, digest, export_jsonl
from ..v23.models import read_jsonl
from .generate import packets, protocol


def tasks(data):
    result = []
    for item in packets(data):
        result.append(
            {
                "key": digest(item)[:12],
                "question": item["question"],
                "notes": [
                    f"[{i}] {n['title']}. {n['text']}" for i, n in enumerate(item["context"], 1)
                ],
            }
        )
    random.Random(702).shuffle(result)
    return result


def export_assistant(data, folder):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "instruction.txt").write_text(protocol(data)["instruction"], encoding="utf-8")
    jobs = tasks(data)
    for n in (0, 1):
        export_jsonl(folder / f"queue{n}.jsonl", jobs[n::2])


def assistant_records(data, folder):
    jobs = tasks(data)
    outputs = {}
    instruction = protocol(data)["instruction"]
    for n in (0, 1):
        answers = read_jsonl(folder / f"answers{n}.jsonl")
        keys = {job["key"] for job in jobs[n::2]}
        check(len(keys) == len(answers), "Unexpected number of assistant outputs")
        for row in answers:
            check(
                set(row) == {"key", "answer"}
                and row["key"] in keys
                and row["key"] not in outputs
                and isinstance(row["answer"], str),
                "Invalid assistant response",
            )
            outputs[row["key"]] = row["answer"]
    return {
        item["id"]: {
            "id": item["id"],
            "model": "assistant",
            "binding": digest([instruction, item]),
            "answer": outputs[digest(item)[:12]],
        }
        for item in packets(data)
    }
