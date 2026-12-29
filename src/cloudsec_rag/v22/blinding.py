"""Reproduce the two independent review orders without exporting a model key."""

import json
import random
import shutil
from pathlib import Path

from ..v2.dataset import _unique_object
from .assessment import (
    SYSTEMS,
    annotation_key,
    check_rankings,
    check_substitutes,
    evaluate_record,
    read_jsonl,
)
from .generate import SYSTEM, binding
from .suite import check, digest, export_jsonl, load, verified_packets


def _inputs(data, out):
    packets, settings = verified_packets(data, out)
    check(
        len(packets) == 60 and settings["models"] == SYSTEMS[:-1],
        "Expected the V2.2 run",
    )
    reports = json.loads((out / "retrieval.json").read_text(encoding="utf-8"))["reports"]
    # Generation packets intentionally omit reference answers and evidence.
    _, fresh, _, protocol, _ = load(data)
    check_rankings(fresh, reports["fresh"], protocol["methods"])
    answers = {}
    for model in SYSTEMS:
        path = out / f"{model}.jsonl"
        if model == "assistant" and not path.exists():
            frozen = read_jsonl(data / "v22/reviews/responses.jsonl")
            rows = [r for r in frozen if r["model"] == model]
        else:
            rows = read_jsonl(path)
        by_id = {r["id"]: r for r in rows}
        check(
            len(rows) == len(by_id) and set(by_id) == {p["id"] for p in packets},
            f"Missing, duplicate or unexpected responses for {model}",
        )
        for p in packets:
            row = by_id[p["id"]]
            expected = digest([SYSTEM, p]) if model == "assistant" else binding(model, p, settings)
            check(
                row["model"] == model
                and row["binding"] == expected
                and isinstance(row["answer"], str),
                f"Invalid or stale {model} response for {p['id']}",
            )
            answers[p["id"], model] = row
    return reports, settings, packets, answers


def _batches(reports, packets, answers):
    tickets = reports["fresh"]["results"]
    for start in range(0, len(packets), 10):
        part = start // 10 + 1
        for reviewer in "ab":
            batch, keys = [], {}
            for i in range(start, start + 10):
                p = packets[i]
                models = SYSTEMS.copy()
                random.Random(f"{part}-{reviewer}-{p['id']}").shuffle(models)
                candidates = {}
                for model in models:
                    tag = digest([model, p["id"], reviewer])[:7]
                    check(tag not in keys, "Duplicate review tag")
                    keys[tag] = (p["id"], model)
                    candidates[tag] = answers[keys[tag]]["answer"]
                batch.append(
                    {
                        "question": p["question"],
                        "reference": tickets[i]["answer"],
                        "notes": [n["title"] + ". " + n["text"] for n in p["context"]],
                        "answers": candidates,
                    }
                )
            yield f"{part}{reviewer}", batch, keys


def export_reviews(data: Path, out: Path, blind: Path):
    reports, _, packets, answers = _inputs(data, out)
    rubric = (data / "v22/rubric.md").read_bytes()
    batches = list(_batches(reports, packets, answers))
    blind.mkdir(parents=True, exist_ok=False)
    (blind / "rubric.md").write_bytes(rubric)
    for name, batch, _ in batches:
        export_jsonl(blind / f"{name}.jsonl", batch)


def import_reviews(data: Path, out: Path, blind: Path, records: Path):
    check(
        not records.resolve().is_relative_to(blind.resolve()),
        "Keep records outside the blind folder",
    )
    reports, settings, packets, answers = _inputs(data, out)
    check(
        (blind / "rubric.md").read_bytes() == (data / "v22/rubric.md").read_bytes(),
        "Changed rubric",
    )
    votes = {key: [] for key in answers}
    for name, batch, keys in _batches(reports, packets, answers):
        # Compare the serialized input so a change in candidate order also fails.
        expected = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in batch)
        path = blind / f"{name}.jsonl"
        check(path.read_text(encoding="utf-8") == expected, f"Changed review input {path}")
        path = blind / f"votes{name}.jsonl"
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                vote = json.loads(line, object_pairs_hook=_unique_object)
                check(
                    set(vote) == {"tag", "grade", "supported", "reason"}
                    and vote["tag"] in keys
                    and isinstance(vote["reason"], str),
                    f"Invalid vote or duplicate tag at {path}:{number}",
                )
                votes[keys.pop(vote.pop("tag"))].append(vote)
        check(not keys, f"Missing votes in {path}")

    reviews = {}
    for ticket, p in zip(reports["fresh"]["results"], packets, strict=True):
        for model in SYSTEMS:
            key = p["id"], model
            review = {
                "model": model,
                "id": p["id"],
                "votes": votes[key],
                "binding": annotation_key(ticket, p, answers[key]),
            }
            evaluate_record(ticket, p, answers[key], review, settings)
            reviews[key] = review
    substitutions = data / "v22/reviews/substitutions.jsonl"
    check_substitutes(reports, read_jsonl(substitutions))
    records.mkdir(parents=True, exist_ok=False)
    export_jsonl(records / "responses.jsonl", (answers[k] for k in sorted(answers)))
    export_jsonl(records / "votes.jsonl", (reviews[k] for k in sorted(reviews)))
    shutil.copyfile(substitutions, records / substitutions.name)
