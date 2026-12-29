"""Retrieve cited notes for a new question using the frozen V2.2 index."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ..v2.neural import SHORTLIST, rerank
from ..v2.semantic import MiniLM, embeddings, encoder_inputs, retrieval
from .suite import check, load


def search(
    question: str, *, data: Path, cache: Path, model: Path, method: str = "hybrid", k: int = 5
) -> list[dict]:
    question = question.strip()
    check(question, "Enter a non-empty question")
    check(method in ("hybrid", "tuned"), "Choose hybrid or tuned")
    check(1 <= k <= SHORTLIST, f"--k must be between 1 and {SHORTLIST}")
    check(cache.is_file(), f"Missing {cache}. Run scripts/benchmark_v22.py first.")
    old, fresh, weights, _, _ = load(data)

    # Validate the entire cache key, then retain only the note and sentence vectors.
    benchmark = [c.question for c in old.cases + fresh.cases]
    texts = encoder_inputs(fresh.notes, benchmark)
    corpus = embeddings(texts, cache=cache)[: len(texts) - len(benchmark)]
    query = MiniLM(model).encode([question])
    with threadpool_limits(limits=1):
        scores, features, _ = retrieval(fresh.notes, [question], np.vstack((corpus, query)))
        hybrid = scores["hybrid"]
        order = (
            rerank(hybrid, features, weights)
            if method == "tuned"
            else np.argsort(-hybrid, axis=1, kind="stable")
        )
    return [dict(rank=rank, **asdict(fresh.notes[i])) for rank, i in enumerate(order[0, :k], 1)]
