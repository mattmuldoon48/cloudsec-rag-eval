"""Post hoc retrieval-depth diagnostic. Use cached vectors and frozen weights only."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from itertools import accumulate
from pathlib import Path
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits

from ..v2.benchmark import summarize
from ..v2.dataset import Dataset, _unique_object
from ..v2.experiment import save
from ..v2.neural import rerank
from ..v2.semantic import embeddings, encoder_inputs, retrieval
from .suite import check, load

CUTOFFS = (3, 5, 8, 10, 15, 20)
METHODS = ("hybrid", "tuned")


def cached_rankings(notes, questions, weights, cache: Path):
    """Extend suite.rank to depth 20 without passing a fallback encoder directory."""
    vectors = embeddings(encoder_inputs(notes, questions), cache=cache)
    with threadpool_limits(limits=1):
        scores, features, _ = retrieval(notes, questions, vectors)
        hybrid = scores["hybrid"]
        orders = {
            "hybrid": np.argsort(-hybrid, axis=1, kind="stable"),
            "tuned": rerank(hybrid, features, weights),
        }
    return {
        method: [[notes[i].id for i in row[: CUTOFFS[-1]]] for row in matrix]
        for method, matrix in orders.items()
    }


def measure(data: Dataset, rankings, report, split: str):
    check(
        report["split"] == split and report["dataset"] == data.fingerprint, f"Stale {split} split"
    )
    check(report["notes"] == {n.id: asdict(n) for n in data.notes}, f"Stale {split} notes")
    sizes = {n.id: len(n.title.split()) + len(n.text.split()) for n in data.notes}
    results = []
    for i, (case, saved) in enumerate(zip(data.cases, report["results"], strict=True)):
        check(
            all(saved[key] == val for key, val in asdict(case).items()), f"Stale ticket {case.id}"
        )
        row = {"id": case.id}
        for method in METHODS:
            ranked = rankings[method][i]
            check(
                ranked[:5] == saved["rankings"][method],
                f"Top five differ for {split}/{case.id}/{method}",
            )
            positions = {key: rank for rank, key in enumerate(ranked, 1)}
            check(
                len(ranked) == len(positions) == CUTOFFS[-1] and positions.keys() <= sizes.keys(),
                f"Invalid ranking for {split}/{case.id}/{method}",
            )
            words = list(accumulate(sizes[key] for key in ranked))
            complete = case.evidence.keys() <= positions.keys()
            row[method] = {
                "first_complete": max(positions[key] for key in case.evidence)
                if complete
                else None,
                "words": [words[k - 1] for k in CUTOFFS],
            }
        check(
            set(rankings["hybrid"][i]) == set(rankings["tuned"][i]),
            f"Reranking changed the top 20 for {split}/{case.id}",
        )
        results.append(row)

    metrics = []
    for metric in summarize(data, rankings, CUTOFFS):
        if metric["group"] != "all":
            continue
        k, method = metric["k"], metric["method"]
        if k in (3, 5):
            check(metric in report["metrics"], f"Stale metrics for {split}/{method} at {k}")
        index = CUTOFFS.index(k)
        metrics.append(
            {
                **{key: metric[key] for key in ("method", "k", "complete", "count", "recall")},
                "mean_words": round(mean(row[method]["words"][index] for row in results), 2),
            }
        )
    return {"dataset": data.fingerprint, "metrics": metrics, "results": results}


def run(data: Path, cache: Path, out: Path):
    raw = (out / "retrieval.json").read_bytes()
    saved = json.loads(raw, object_pairs_hook=_unique_object)
    old, fresh, weights, protocol, _ = load(data)
    check(saved["protocol"] == protocol, "Mismatched retrieval protocol")
    base = cached_rankings(old.notes, [c.question for c in old.cases], weights, cache / "base.npz")
    enlarged = cached_rankings(
        fresh.notes, [c.question for c in old.cases + fresh.cases], weights, cache / "expanded.npz"
    )
    n = len(old.cases)
    batches = {
        "base": (old, base),
        "expanded": (Dataset(fresh.notes, old.cases), {m: v[:n] for m, v in enlarged.items()}),
        "fresh": (fresh, {m: v[n:] for m, v in enlarged.items()}),
    }
    result = {
        "schema": "cloudsec-depth/v2.2",
        "post_hoc": True,
        "retrieval_sha256": hashlib.sha256(raw).hexdigest(),
        "cutoffs": list(CUTOFFS),
        "word_count": (
            "Whitespace-separated words in note titles and bodies only. "
            "Excludes prompt, question and metadata."
        ),
        "reports": {
            split: measure(dataset, ranks, saved["reports"][split], split)
            for split, (dataset, ranks) in batches.items()
        },
    }
    save(out / "depth.json", result)
    return result
