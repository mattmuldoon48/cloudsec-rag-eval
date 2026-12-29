"""Offline document retrieval, with the all-required-sources metric as the primary outcome."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from math import log2
from pathlib import Path
from statistics import mean

import numpy as np
import sklearn

from .dataset import Case, Dataset, independent_training
from .rank import rankings, tokens


def score(case: Case, ranked: list[str], k: int) -> tuple[float, bool, float]:
    if k < 1 or k > len(ranked) or len(set(ranked)) != len(ranked):
        raise ValueError("Invalid cutoff or repeated retrieval result")
    hits = [i for i, doc in enumerate(ranked[:k]) if doc in case.evidence]
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(case.evidence))))
    gain = sum(1 / log2(i + 2) for i in hits)
    return len(hits) / len(case.evidence), len(hits) == len(case.evidence), gain / ideal


def summarize(data, ranks, cutoffs):
    slices = defaultdict(list)
    for idx, case in enumerate(data.cases):
        for key in ["all", f"need_{len(case.evidence)}", case.scope]:
            slices[key].append(idx)
    metrics = []
    for name, matrix in ranks.items():
        for k in cutoffs:
            results = [score(case, row, k) for case, row in zip(data.cases, matrix, strict=True)]
            for group, indexes in slices.items():
                recall, complete, ndcg = zip(*(results[i] for i in indexes))
                metrics.append(
                    {
                        "method": name,
                        "k": k,
                        "group": group,
                        "count": len(indexes),
                        "complete": sum(complete),
                        "recall": round(mean(recall), 6),
                        "ndcg": round(mean(ndcg), 6),
                    }
                )
    return metrics


def evaluate(data: Dataset, cutoffs=(3, 5), supervised=True, *, development=None) -> dict:
    if not cutoffs or not all(type(k) is int and 1 <= k <= len(data.notes) for k in cutoffs):
        raise ValueError("Cutoffs must be positive integers up to the number of notes")
    ks = sorted(set(cutoffs))
    train = independent_training(development, data) if development is not None else None
    ranks, folds = rankings(data, max(ks), supervised=supervised, training=train)
    return {
        "schema": "cloudsec-retrieval/v2",
        "dataset": data.fingerprint,
        "split": "challenge" if train else "development",
        "training": (
            {"fingerprint": train.fingerprint, "questions": len(train.cases)}
            if train and supervised
            else None
        ),
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__},
        "cutoffs": ks,
        "notes": {n.id: asdict(n) for n in data.notes},
        "metrics": summarize(data, ranks, ks),
        "results": [
            dict(
                **asdict(case),
                scope=case.scope,
                fold=int(folds[i]) if folds is not None else None,
                rankings={name: matrix[i] for name, matrix in ranks.items()},
            )
            for i, case in enumerate(data.cases)
        ],
    }


def write_candidates(report: dict, output: Path) -> None:
    """A review queue, never a presumed ground-truth negative or a final test set."""
    if report["split"] != "development":
        raise ValueError("Candidate mining is for development questions only")
    with output.open("x", encoding="utf-8") as f:
        for row in report["results"]:
            terms = set(tokens(row["question"]))
            for doc_id in row["rankings"]["bm25"]:
                note = report["notes"][doc_id]
                if not terms.intersection(tokens(note["title"] + " " + note["text"])):
                    continue
                if doc_id not in row["evidence"]:
                    record = {
                        "question_id": row["id"],
                        "fold": row["fold"],
                        "question": row["question"],
                        "positive_spans": row["evidence"],
                        "candidate_id": doc_id,
                        "candidate_text": report["notes"][doc_id]["text"],
                        "relevant": None,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")


def render_html(report: dict, challenge: dict | None = None) -> str:
    """Make a standalone, offline report. Data cannot terminate the JSON script tag."""
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    reports = [report] if challenge is None else [report, challenge]
    payload = json.dumps(reports, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__BENCHMARK_DATA__", payload)
