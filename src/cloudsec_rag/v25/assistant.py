"""Export question-only packets and bind each anonymous assistant answer to its input."""

from __future__ import annotations

import random

from ..v22.suite import check, digest, export_jsonl
from ..v23.models import read_jsonl
from .packets import config, question_text


def jobs(data, arm, items):
    instruction = config(data)["instruction"]
    output = []
    for item in items:
        user = question_text(item["question"], item["context"])
        output.append({"key": digest([arm, item, instruction])[:16], "input": user})
    random.Random(182 if arm == "fixed" else 391).shuffle(output)
    return output


def export_inputs(data, arms, folder):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "instruction.txt").write_text(config(data)["instruction"], encoding="utf-8")
    for arm, items in arms.items():
        batch = jobs(data, arm, items)
        for i in range(3):
            export_jsonl(folder / f"{arm}{i}.jsonl", batch[i::3])


def responses(data, arm, items, folder):
    batch = jobs(data, arm, items)
    answers = {}
    for i in range(3):
        expected = {j["key"] for j in batch[i::3]}
        rows = read_jsonl(folder / f"{arm}{i}.jsonl")
        check(len(rows) == len(expected), "Incomplete assistant responses")
        for r in rows:
            check(
                set(r) == {"key", "answer"}
                and r["key"] in expected
                and r["key"] not in answers
                and isinstance(r["answer"], str),
                "Invalid assistant response",
            )
            answers[r["key"]] = r["answer"]
    out = {}
    for item in items:
        binding = digest([arm, item, config(data)["instruction"]])
        out[item["id"]] = {
            "id": item["id"],
            "model": arm,
            "binding": binding,
            "answer": answers[binding[:16]],
        }
    return out
