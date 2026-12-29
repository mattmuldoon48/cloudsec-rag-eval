"""Create balanced, label-free assignments from the frozen V2.3 retrieval engine."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from ..v2.dataset import Dataset, _unique_object
from ..v22.suite import check, digest, export_jsonl
from ..v24.generate import protocol as previous
from ..v25.packets import question_text, snapshot

ARMS = ("ten", "adaptive")
CLOUDS = ("aws", "azure", "gcp")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def read_rows(path: Path):
    return [
        json.loads(s, object_pairs_hook=_unique_object)
        for s in path.read_text(encoding="utf-8").splitlines()
    ]


def rubric(data):
    return (
        (data / "v22/rubric.md")
        .read_text(encoding="utf-8")
        .replace("five numbered notes", "numbered notes")
        .replace("the five notes", "the supplied notes")
    )


def build(data, engine):
    excluded = set(previous(data)["groups"]["paired"] + previous(data)["groups"]["transfer"])
    excluded.update(r["id"] for r in snapshot(data))
    check(len(excluded) == 48, "Unexpected previous sample")
    selected = [i for i, c in enumerate(engine.tickets) if c.id not in excluded]
    cases = [engine.tickets[i] for i in selected]
    check(
        len({c.id for c in cases}) == len(cases) == 108
        and Counter((c.scope, len(c.evidence)) for c in cases)
        == {(c, n): 18 for c in CLOUDS for n in (2, 3)},
        "Changed provider or evidence mix",
    )
    ranked = engine.batch(cases, engine.test_vectors[selected], "answer26")
    notes = {n.id: {"title": n.title, "text": n.text, "id": n.id} for n in engine.notes}
    items = []
    for c, fixed, auto in zip(cases, ranked["10"]["rows"], ranked["adaptive"]["rows"], strict=True):
        short, long = sorted([fixed["ranked"], auto["ranked"]], key=len)
        check(
            short == long[: len(short)]
            and len(fixed["ranked"]) == 10
            and len(auto["ranked"]) in (5, 8, 10, 15),
            "Inconsistent retrieval prefixes",
        )
        items.append(
            {
                "id": c.id,
                "question": c.question,
                "context": [notes[k] for k in long],
                "depth": len(auto["ranked"]),
            }
        )
    return cases, items


def design(data, engine, cases, items):
    return {
        "version": "2.6",
        "corpus": engine.corpus,
        "sample": "All V2.3 existing tickets absent from V2.4 and V2.5 scored groups. Previously used in retrieval studies.",
        "cases": Dataset(engine.notes, cases).fingerprint,
        "packets": digest(items),
        "instruction": previous(data)["instruction"],
        "rubric": digest(rubric(data)),
        "primary": "Paired change in both-correct-and-supported count between fixed ten and adaptive. Compare context words, complete inputs and citation coverage separately.",
        "secondary": "Same-depth controls, cloud breakdowns and two-sided exact McNemar tests. Local structured generation compared separately with the original 9B responses on all 12 V2.5 tickets.",
        "allocation": "Six shuffled sessions of 36 questions, balanced by cloud and arm. Each pair goes to distinct sessions. Reviewers see only anonymous answers, references and the supplied evidence for each candidate.",
    }


def inputs(data, engine):
    cases, items = build(data, engine)
    spec = read_json(data / "v26/protocol.json")
    check(spec == design(data, engine, cases, items), "Frozen V2.6 design or inputs changed")
    return cases, items, spec["instruction"]


def packet(item, arm):
    check(arm in ARMS, "Unknown retrieval method")
    return {
        "id": item["id"],
        "question": item["question"],
        "context": item["context"][: 10 if arm == "ten" else item["depth"]],
    }


def batches(cases, items, instruction):
    batches = [[] for _ in range(6)]
    lookup = {}
    for cloud in CLOUDS:
        selected = [p for c, p in zip(cases, items, strict=True) if c.scope == cloud]
        random.Random("v26-" + cloud).shuffle(selected)
        for i, item in enumerate(selected):
            for j, arm in enumerate(ARMS):
                p = packet(item, arm)
                key = digest([arm, p, instruction])[:16]
                check(key not in lookup, "Repeated answer tag")
                lookup[key] = (item["id"], arm)
                dest = (i + j * (1 + (i // 6) % 5)) % 6
                batches[dest].append(
                    {"key": key, "input": question_text(p["question"], p["context"])}
                )
    for i, rows in enumerate(batches):
        random.Random(2160 + i).shuffle(rows)
        check(len(rows) == len({lookup[r["key"]][0] for r in rows}) == 36, "Unbalanced batch")
    return batches, lookup


def export_questions(data, engine, dest):
    cases, items, instruction = inputs(data, engine)
    jobs, _ = batches(cases, items, instruction)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "instruction.txt").write_text(instruction, encoding="utf-8")
    for i, rows in enumerate(jobs):
        export_jsonl(dest / f"q{i}.jsonl", rows)
