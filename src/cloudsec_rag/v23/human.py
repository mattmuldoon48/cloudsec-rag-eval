"""Build a frozen review queue and validate decisions before emitting a separate subset."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from ..v2.dataset import _unique_object, normalized
from ..v22.assessment import check_rankings
from ..v22.suite import check, digest, export_jsonl, load

SCHEMA = "cloudsec-human/v2.3"
# Only the ordered hybrid top-five lists determine the sample. Ignore timestamps and
# machine-specific report metadata, but reject a different ranking of the same split.
HYBRID_RANKINGS = "573aada8b5b708af643f87bb99cc5cba7c9a498f55bb148d50bd847f827f9165"
DECISIONS = ("approve", "correct", "flag", "exclude")


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    check(isinstance(data, dict), "Expected a JSON object")
    return data


def sample(cases, ranks):
    """Two tickets per provider and source count. Prefer one miss and one hit if available."""
    chosen = []
    for provider in ("aws", "azure", "gcp"):
        for count in (2, 3):
            group = sorted(
                (c for c in cases if c.scope == provider and len(c.evidence) == count),
                key=lambda c: c.id,
            )
            check(len(group) >= 2, f"Insufficient tickets for {provider}, {count} sources")
            hits = [c for c in group if c.evidence.keys() <= set(ranks[c.id])]
            misses = [c for c in group if c not in hits]
            chosen.extend(
                sorted([hits[0], misses[0]], key=lambda c: c.id) if hits and misses else group[:2]
            )
    return chosen


def build_queue(data: Path, retrieval: Path) -> dict:
    _, fresh, _, protocol, _ = load(data)
    run = read_json(retrieval)
    check(run["protocol"] == protocol, "Unexpected retrieval protocol")
    report = run["reports"]["fresh"]
    check(report["split"] == "fresh", "Expected V2.2 fresh tickets")
    check_rankings(fresh, report, protocol["methods"])
    ranks = {r["id"]: r["rankings"]["hybrid"] for r in report["results"]}
    check(digest(list(ranks.items())) == HYBRID_RANKINGS, "Expected the frozen V2.2 hybrid ranking")
    tickets = []
    for c in sample(fresh.cases, ranks):
        sources = [report["notes"][k] | {"excerpt": text} for k, text in c.evidence.items()]
        tickets.append(
            {
                "id": c.id,
                "provider": c.scope,
                "question": c.question,
                "answer": c.answer,
                "sources": sources,
            }
        )
    payload = {"schema": SCHEMA, "dataset": fresh.fingerprint, "tickets": tickets}
    return payload | {"queue": digest(payload)}


def export_form(queue: dict, output: Path) -> None:
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    payload = json.dumps(queue, ensure_ascii=False).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__REVIEW_QUEUE__", payload), encoding="utf-8")


def _text(value, limit):
    return (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and value == value.strip()
        and value.replace("\n", " ").isprintable()
    )


def validate(queue: dict, receipt: dict):
    """Require an explicit, self-attested decision. Missing rows stay unreviewed."""
    tickets = {t["id"]: t for t in queue["tickets"]}
    fields = {"schema", "dataset", "queue", "reviewer", "attested", "exported_at", "decisions"}
    check(isinstance(receipt, dict) and set(receipt) == fields, "Unexpected review fields")
    for key in ("schema", "dataset", "queue"):
        check(receipt[key] == queue[key], f"Changed review {key}")
    check(receipt["attested"] is True, "A reviewer must explicitly attest to the decisions")
    check(
        _text(receipt["reviewer"], 100) and "\n" not in receipt["reviewer"],
        "Reviewer name or alias required",
    )
    date = receipt["exported_at"]
    check(isinstance(date, str) and date.endswith("Z"), "Expected a UTC export date")
    when = datetime.fromisoformat(date)
    check(when.tzinfo == UTC, "Expected a UTC export date")
    decisions = receipt["decisions"]
    check(
        isinstance(decisions, list) and 0 < len(decisions) <= len(tickets),
        "Expected at least one decision and no extra tickets",
    )
    verified = []
    seen = set()
    counts = Counter()
    for row in decisions:
        check(
            isinstance(row, dict)
            and set(row) == {"id", "decision", "checked", "comment", "correction"},
            "Unexpected decision fields",
        )
        key = row["id"]
        check(
            isinstance(key, str) and key in tickets and key not in seen,
            "Unknown or duplicate ticket",
        )
        seen.add(key)
        ticket = tickets[key]
        choice = row["decision"]
        check(choice in DECISIONS, f"Invalid decision for {key}")
        check(_text(row["comment"], 2000), f"Missing or invalid rationale for {key}")
        check(
            isinstance(row["checked"], list) and all(isinstance(k, str) for k in row["checked"]),
            f"Invalid source checks for {key}",
        )
        checked = set(row["checked"])
        evidence = {s["id"]: s["excerpt"] for s in ticket["sources"]}
        check(
            len(checked) == len(row["checked"]) and checked <= evidence.keys(),
            f"Unknown or repeated source for {key}",
        )
        answer = ticket["answer"]
        if choice == "correct":
            corrected = row["correction"]
            check(
                _text(corrected, 4000) and normalized(corrected) and corrected != answer,
                f"Expected revised answer for {key}",
            )
            answer = corrected
        else:
            check(row["correction"] == "", f"Unexpected correction for {key}")
        if choice in ("approve", "correct"):
            check(checked == evidence.keys(), f"Verify every source before accepting {key}")
            verified.append(
                {"id": key, "question": ticket["question"], "answer": answer, "evidence": evidence}
            )
        counts[choice] += 1
    summary = {
        "schema": SCHEMA,
        "dataset": queue["dataset"],
        "queue": queue["queue"],
        "provenance": "self-attested human review",
        "reviewer": receipt["reviewer"],
        "exported_at": date,
        "total": len(tickets),
        "reviewed": len(seen),
        "verified": len(verified),
        "unreviewed": sorted(set(tickets) - seen),
        "counts": {k: counts[k] for k in DECISIONS},
        "receipt_sha256": digest(receipt),
    }
    return summary, verified


def import_decisions(queue: dict, receipt: dict, output: Path):
    summary, verified = validate(queue, receipt)
    output.mkdir(parents=True, exist_ok=False)
    for name, payload in (("summary", summary), ("decisions", receipt)):
        (output / f"{name}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    export_jsonl(output / "verified.jsonl", verified)
    return summary
