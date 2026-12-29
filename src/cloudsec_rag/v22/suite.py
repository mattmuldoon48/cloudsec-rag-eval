"""Evaluate a fixed retrieval recipe on a growing corpus and a fresh set of tickets."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from ..v2.dataset import (
    HOSTS,
    Case,
    Dataset,
    Note,
    _fields,
    _rows,
    load_dataset,
    normalized,
)
from ..v2.expanded import expanded, separate
from ..v2.experiment import id_lists, save, summary
from ..v2.neural import rerank
from ..v2.semantic import embeddings, encoder_inputs, retrieval


def check(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def origin(url):
    parts = urlsplit(url)
    return (parts.netloc, parts.path.rstrip("/"), parts.fragment)


def notes_for(base, root, protocol):
    notes = {n.id: n for n in base.notes}
    bodies = {normalized(n.text) for n in notes.values()}
    links = {origin(n.url) for n in notes.values()}
    for loc, row in _rows(root / "sources"):
        _fields(row, {"id", "title", "url", "text"}, loc)
        n = Note(**row)
        region = n.id.split("_")[0]
        check(
            region in protocol["sources"]["providers"] and n.id.startswith(region + "_v22_"),
            f"Bad provider in {loc}",
        )
        parts = urlsplit(n.url)
        check(
            parts.scheme == "https"
            and parts.netloc in HOSTS[region]
            and parts.path.strip("/")
            and not re.search(r"\s", n.url),
            f"Bad source in {loc}",
        )
        check(
            n.id not in notes and normalized(n.text) not in bodies, f"Duplicate ID or body in {loc}"
        )
        check(origin(n.url) not in links, f"Duplicate source link in {loc} {n.url}")
        links.add(origin(n.url))
        notes[n.id] = n
        bodies.add(normalized(n.text))
    check(len(notes) >= protocol["sources"]["minimum_total"], "Too few notes")
    return [notes[key] for key in sorted(notes)]


def fresh_cases(root, additions, previous, protocol):
    ids = {c.id for c in previous}
    seen = {normalized(c.question) for c in previous}
    groups = set()
    dist = Counter()
    out = []
    for loc, row in _rows(root / "tickets"):
        _fields(row, {"id", "question", "evidence", "answer"}, loc)
        c = Case(**row)
        question = normalized(c.question)
        check(c.id not in ids and question and question not in seen, f"Overlapping prompt in {loc}")
        check(isinstance(c.evidence, dict) and len(c.evidence) in (2, 3), f"Bad evidence in {loc}")
        check(
            c.scope in protocol["sources"]["providers"]
            and re.fullmatch(f"fresh_{c.scope}_[0-9]{{3}}", c.id),
            f"Incorrect ticket scope in {loc}",
        )
        check(c.group not in groups, f"Duplicate evidence set in {loc}")
        for key, span in c.evidence.items():
            check(
                key in additions
                and isinstance(span, str)
                and span.strip()
                and span in additions[key].text,
                f"Unknown or old note or missing span in {loc} ({key})",
            )
        groups.add(c.group)
        seen.add(question)
        ids.add(c.id)
        dist[c.scope, len(c.evidence)] += 1
        out.append(c)
    expected = {
        (p, int(k)): count
        for p in protocol["sources"]["providers"]
        for k, count in protocol["fresh_per_provider"].items()
    }
    check(dist == expected, f"Unbalanced tickets {dist}")
    return sorted(out, key=lambda c: c.id)


def load(root: Path):
    extra = root / "v22"
    protocol = json.loads((extra / "protocol.json").read_text(encoding="utf-8"))
    dev = expanded(root / "v2")
    original = load_dataset(root / "v2", challenge=True)
    check(
        Dataset(dev.notes, []).fingerprint == protocol["base_corpus"]
        and original.notes == dev.notes,
        "Original notes changed",
    )
    splits = json.loads((extra / "splits.json").read_text(encoding="utf-8"))
    check(
        original.fingerprint == splits["original"] and dev.fingerprint == splits["development"],
        "Original splits changed",
    )
    training, _ = separate(dev, original)
    check(training.fingerprint == protocol["training"], "V2.1 training data changed")
    gen = protocol["generation"]
    check(
        gen["method"] == "hybrid" and gen["k"] == 5 and gen["reference_visible"] is False,
        "Unexpected generation protocol",
    )
    weights = extra / "frozen-v21.npz"
    check(file_hash(weights) == protocol["ranker_sha256"], "Expected the frozen V2.1 reranker")
    with np.load(weights, allow_pickle=False) as w:
        check(
            str(w["train"]) == protocol["training"] and str(w["corpus"]) == protocol["base_corpus"],
            "Mismatched frozen model",
        )
        head = dict(w)
    notes = notes_for(original, extra, protocol)
    old_ids = {n.id for n in original.notes}
    additions = {n.id: n for n in notes if n.id not in old_ids}
    previous = dev.cases + original.cases
    cases = fresh_cases(extra, additions, previous, protocol)
    check(Dataset(notes, cases).fingerprint == splits["fresh"], "Frozen fresh split changed")
    check(
        len({k for c in cases for k in c.evidence}) == sum(len(c.evidence) for c in cases),
        "Repeated reference note across fresh tickets",
    )
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    matrix = vec.fit_transform([c.question for c in previous])
    similarities = (vec.transform([c.question for c in cases]) @ matrix.T).toarray()
    check(similarities.max() < 0.50, "New prompt too close to an existing case")
    audit = {
        "new_notes": len(additions),
        "previous_prompts": len(previous),
        "max_char_similarity": round(float(similarities.max()), 5),
        "number_of_cited_new_notes": len({k for c in cases for k in c.evidence}),
        "providers": dict(Counter(n.id.split("_")[0] for n in notes)),
    }
    return original, Dataset(notes, cases), head, protocol, audit


def rank(notes, questions, weights, methods, cache, model):
    texts = encoder_inputs(notes, questions)
    vectors = embeddings(texts, folder=model, cache=cache)
    with threadpool_limits(limits=1):
        scores, features, _ = retrieval(notes, questions, vectors)
        orders = {}
        for name in methods:
            orders[name] = (
                rerank(scores["hybrid"], features, weights)
                if name == "tuned"
                else np.argsort(-scores[name], axis=1, kind="stable")
            )
    return id_lists(notes, orders)


def packet(report, row):
    context = [report["notes"][k] for k in row["rankings"]["hybrid"]]
    return {
        "id": row["id"],
        "question": row["question"],
        "context": [{k: n[k] for k in ("id", "title", "text")} for n in context],
    }


def export_jsonl(path, items):
    with path.open("w", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def run(data, cache, model, out):
    old, fresh, weights, protocol, checks = load(data)
    methods = protocol["methods"]
    baseline = rank(
        old.notes, [c.question for c in old.cases], weights, methods, cache / "base.npz", model
    )
    enlarged = rank(
        fresh.notes,
        [c.question for c in old.cases + fresh.cases],
        weights,
        methods,
        cache / "expanded.npz",
        model,
    )
    split = len(old.cases)
    reports = {
        "base": summary(old, baseline, "base"),
        "expanded": summary(
            Dataset(fresh.notes, old.cases), {k: v[:split] for k, v in enlarged.items()}, "expanded"
        ),
        "fresh": summary(fresh, {k: v[split:] for k, v in enlarged.items()}, "fresh"),
    }
    for r in reports.values():
        r["schema"] = "cloudsec-transfer/v2.2"
    fresh_report = reports["fresh"]
    packets = [packet(fresh_report, r) for r in fresh_report["results"]]
    out.mkdir(parents=True, exist_ok=True)
    checks["packets_sha256"] = digest(packets)
    export_jsonl(out / "packets.jsonl", packets)
    save(out / "retrieval.json", {"protocol": protocol, "checks": checks, "reports": reports})
    return checks, reports


def verified_packets(data, out):
    result = json.loads((out / "retrieval.json").read_text(encoding="utf-8"))
    expected = json.loads((data / "v22/protocol.json").read_text(encoding="utf-8"))
    check(result["protocol"] == expected, "Mismatched protocol")
    report = result["reports"]["fresh"]
    reference = json.loads((data / "v22/splits.json").read_text(encoding="utf-8"))
    check(report["dataset"] == reference["fresh"], "Mismatched fresh split")
    packets = [
        json.loads(s) for s in (out / "packets.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    check(
        len(packets)
        == len(expected["sources"]["providers"]) * sum(expected["fresh_per_provider"].values()),
        "Truncated packets",
    )
    check(digest(packets) == result["checks"]["packets_sha256"], "Packet digest mismatch")
    check(
        packets == [packet(report, row) for row in report["results"]],
        "Context does not match rankings",
    )
    check(len({p["id"] for p in packets}) == len(packets), "Repeated packet ID")
    return packets, expected["generation"]
