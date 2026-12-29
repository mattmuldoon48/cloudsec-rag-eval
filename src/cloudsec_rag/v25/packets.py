"""Rebuild the V2.5 study from source-only retrieval snapshots."""

from __future__ import annotations

import json

from ..v22.suite import check, digest, file_hash, packet
from ..v23.models import read_jsonl
from ..v23.transfer import transfer
from ..v24.generate import packets as prior_packets
from ..v24.generate import protocol as prior_config


def config(data):
    return json.loads((data / "v25/protocol.json").read_text(encoding="utf-8"))


def question_text(question, notes):
    numbered = "\n".join(f"[{i}] {n['title']}. {n['text']}" for i, n in enumerate(notes, 1))
    return f"Notes\n{numbered}\n\nQuestion\n{question}"


def snapshot(data):
    cfg = config(data)
    check(cfg["instruction"] == prior_config(data)["instruction"], "Changed comparison prompt")
    check(file_hash(data / "v22/rubric.md") == cfg["rubric_sha256"], "Changed rubric")
    items = read_jsonl(data / "v25/packets.jsonl")
    check(
        [r["id"] for r in items] == cfg["paired"] + cfg["additional"]
        and digest(items) == cfg["packets_sha256"],
        "Changed input packets",
    )
    return items


def rebuild(data, engine):
    old = prior_packets(data)
    paired = [
        p for p in old if not p["id"].startswith("demo_") and p["id"].endswith(("_001", "_012"))
    ]
    seen = {p["id"] for p in old}
    more, vec = transfer(data, engine)
    rows = engine.batch(more, vec, "transfer")["5"]["rows"]
    notes = {n.id: vars(n) for n in engine.notes}
    extra = [
        packet(
            {"notes": notes},
            {"id": r["id"], "question": r["question"], "rankings": {"hybrid": r["ranked"]}},
        )
        for r in rows
        if r["id"] not in seen
    ]
    check(
        len(paired) == 12 and len(extra) == 24 and len({p["id"] for p in paired + extra}) == 36,
        "Unexpected sample",
    )
    return paired, extra


def verify_inputs(data, engine):
    paired, extra = rebuild(data, engine)
    check(
        paired + extra == snapshot(data),
        "Saved packets disagree with earlier inputs or fresh rankings",
    )
    more, _ = transfer(data, engine)
    cases = {c.id: c for c in engine.tickets + more}
    for group in (paired, extra):
        selected = [cases[p["id"]] for p in group]
        check(
            all(
                sum(c.scope == scope for c in selected) == len(group) // 3
                for scope in ("aws", "azure", "gcp")
            ),
            "Unbalanced providers",
        )
        check(
            sum(len(c.evidence) == 2 for c in selected) == len(group) // 2,
            "Unbalanced evidence counts",
        )
    return cases


def additional_inputs(data, engine):
    """Vary only the prefix of the frozen ranking offered to each additional ticket."""
    config_path = data / "v25/depth-study.json"
    design = json.loads(config_path.read_text(encoding="utf-8"))
    more, vec = transfer(data, engine)
    records = engine.batch(more, vec, "transfer")["adaptive"]["rows"]
    notes = {n.id: vars(n) for n in engine.notes}
    adaptive = {
        r["id"]: packet(
            {"notes": notes},
            {"id": r["id"], "question": r["question"], "rankings": {"hybrid": r["ranked"]}},
        )
        for r in records
    }
    fixed = snapshot(data)[12:]
    full = [adaptive[p["id"]] for p in fixed]
    check(
        all(p == q | {"context": q["context"][:5]} for p, q in zip(fixed, full, strict=True)),
        "Non-matching ranked prefix",
    )
    check(digest(full) == design["adaptive_sha256"], "Adaptive inputs changed")
    return {"fixed": fixed, "adaptive": full}
