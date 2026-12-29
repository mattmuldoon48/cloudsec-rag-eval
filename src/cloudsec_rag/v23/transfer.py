"""Validate the tickets written after the development-only depth rule was frozen."""

from __future__ import annotations

import json
from collections import Counter

from ..v2.dataset import Case, Dataset, _fields, _rows, normalized
from ..v2.expanded import expanded
from ..v2.semantic import embeddings
from ..v22.suite import check, file_hash


def transfer(data, engine):
    providers = ("aws", "azure", "gcp")
    notes = {n.id: n for n in engine.notes}
    seen_questions = {
        normalized(c.question) for c in [*engine.tickets, *expanded(data / "v2").cases]
    }
    used = {key for c in engine.tickets for key in c.evidence}
    cases = []
    for loc, row in _rows(data / "v23/tickets"):
        _fields(row, {"id", "question", "answer", "evidence"}, loc)
        ev = row["evidence"]
        check(isinstance(ev, dict) and len(ev) in (2, 3), f"{loc}: expected two or three sources")
        c = Case(**row)
        q = normalized(c.question)
        check(q and q not in seen_questions, f"{loc}: reused or empty question")
        seen_questions.add(q)
        for key, span in ev.items():
            check(
                key in notes and key.startswith(c.scope + "_v22_") and key not in used,
                f"{loc}: reused or invalid source {key}",
            )
            check(
                isinstance(span, str) and span.strip() and span in notes[key].text,
                f"{loc}: invalid evidence for {key}",
            )
            used.add(key)
        cases.append(c)
    check(
        [c.id for c in cases] == [f"transfer_{p}_{i:03d}" for p in providers for i in range(1, 13)],
        "Unexpected transfer ticket IDs",
    )
    check(
        Counter((c.scope, len(c.evidence)) for c in cases)
        == {(p, n): 6 for p in providers for n in (2, 3)},
        "Unexpected transfer mix",
    )
    check(
        all(c.id.startswith("transfer_" + c.scope + "_") for c in cases), "Wrong transfer provider"
    )
    manifest = json.loads((data / "v23/manifest.json").read_text(encoding="utf-8"))
    check(
        Dataset(engine.notes, cases).fingerprint == manifest["dataset"],
        "Transfer references changed",
    )
    for name in ("policy.json", "transfer.npz"):
        check(
            file_hash(data / "v23" / name) == manifest["sha256"][name],
            f"Frozen file changed: {name}",
        )
    return cases, embeddings([c.question for c in cases], cache=data / "v23/transfer.npz")
