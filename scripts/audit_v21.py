"""Verify the complete training export and rederive metrics from ranked IDs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import _bootstrap
import numpy as np
from threadpoolctl import threadpool_limits

from cloudsec_rag.v2.benchmark import summarize
from cloudsec_rag.v2.dataset import load_dataset
from cloudsec_rag.v2.expanded import expanded, separate
from cloudsec_rag.v2.neural import PAIRS_PER_QUESTION, SHORTLIST
from cloudsec_rag.v2.semantic import embeddings, encoder_inputs, retrieval

ROOT = _bootstrap.PROJECT_ROOT


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_ranks(dataset, report):
    require(dataset.fingerprint == report["dataset"], "Changed dataset")
    require(
        [c.id for c in dataset.cases] == [r["id"] for r in report["results"]],
        "Changed IDs or order",
    )
    note_ids = {n.id for n in dataset.notes}
    methods = {
        "bm25",
        "word",
        "char",
        "rrf",
        "dense",
        "hybrid",
        "learned",
        "warm",
        "tuned",
    }
    for c, row in zip(dataset.cases, report["results"], strict=True):
        require(
            (c.question, c.evidence, c.answer) == (row["question"], row["evidence"], row["answer"]),
            "Changed case content",
        )
        require(set(row["rankings"]) == methods, "Inconsistent method list")
        for top in row["rankings"].values():
            require(
                len(top) == len(set(top)) == 5 and set(top) <= note_ids,
                "Invalid top five",
            )
    matrices = {
        name: [r["rankings"][name] for r in report["results"]]
        for name in report["results"][0]["rankings"]
    }
    require(
        summarize(dataset, matrices, [3, 5]) == report["metrics"],
        "Aggregate scores differ from rankings",
    )


def shortlist_ids(dev, tickets, cache):
    # Rebuild candidate lists independently of the saved rankings and pair sampler.
    queries = [c.question for c in dev.cases + tickets.cases]
    vectors = embeddings(encoder_inputs(dev.notes, queries), cache=cache)
    with threadpool_limits(limits=1):
        scores, _, _ = retrieval(dev.notes, queries, vectors)
    order = np.argsort(-scores["hybrid"][: len(dev.cases)], axis=1, kind="stable")
    return {
        case.id: [dev.notes[j].id for j in row[:SHORTLIST]]
        for case, row in zip(dev.cases, order, strict=True)
    }


def verify_training(pool, metadata, path, shortlists):
    require(pool.fingerprint == metadata["fingerprint"], "Training split changed")
    cases = {c.id: c for c in pool.cases}
    notes = {n.id for n in pool.notes}
    seen = set()
    counts = Counter()
    types = Counter()
    hard = {key: set() for key in cases}
    with path.open(encoding="utf-8") as f:
        for line in f:
            pair = json.loads(line)
            key, doc = pair["question_id"], pair["note_id"]
            require(key in cases and doc in notes, "Unknown or excluded training ID")
            require((key, doc) not in seen, "Duplicate pair")
            seen.add((key, doc))
            source = pair["source"]
            require(
                source in {"reference", "random_unlisted", "hard_unlisted"},
                "Bad provenance",
            )
            require(
                (doc in cases[key].evidence) == pair["listed"] == (source == "reference"),
                "Inconsistent pair label",
            )
            if source == "random_unlisted":
                require(doc not in shortlists[key], "Random pair within shortlist")
            if source == "hard_unlisted":
                hard[key].add(doc)
            counts[key] += 1
            types[source] += 1
    require(
        counts == Counter({k: PAIRS_PER_QUESTION for k in cases}),
        "Training pairs missing",
    )
    for key, case in cases.items():
        expected = [doc for doc in shortlists[key] if doc not in case.evidence]
        n = PAIRS_PER_QUESTION - 6 - len(case.evidence)
        require(hard[key] == set(expected[:n]), "Incorrect hard candidates for " + key)
    require(
        types["reference"] == sum(len(c.evidence) for c in pool.cases),
        "Missing positives",
    )
    require(
        types["reference"] == metadata["positive"]
        and types["hard_unlisted"] == metadata["hard_unlisted"]
        and types["random_unlisted"] == metadata["random_unlisted"]
        and len(seen) == metadata["pairs"],
        "Mismatched training totals",
    )
    return types


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/runs/v21")
    parser.add_argument("--data", type=Path, default=ROOT / "data/v2")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/indexes/v21-vectors.npz")
    args = parser.parse_args()
    dev = expanded(args.data)
    tickets = load_dataset(args.data, challenge=True)
    pool, _ = separate(dev, tickets)
    try:
        train_report, challenge = [
            json.loads((args.out / x).read_text(encoding="utf-8"))
            for x in ("report.json", "challenge.json")
        ]
        verify_ranks(dev, train_report)
        verify_ranks(tickets, challenge)
        slates = shortlist_ids(dev, tickets, args.cache)
        types = verify_training(
            pool, challenge["training"], args.out / "training_pairs.jsonl", slates
        )
        print(
            f"Verified {len(dev.cases)} development cases, {len(tickets.cases)} tickets and {sum(types.values())} pairs"
        )
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
