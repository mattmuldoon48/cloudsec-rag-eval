"""Assemble the additional cases without changing the original V2 data or loaders."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .dataset import Dataset, independent_training, load_dataset, normalized


def expanded(root: Path) -> Dataset:
    old = load_dataset(root)
    addition = load_dataset(root, cases_folder="expansion")
    cases = old.cases + addition.cases
    for field in ("id", "question"):
        values = Counter(normalized(getattr(c, field)) for c in cases)
        if len(values) != len(cases):
            raise ValueError(f"Duplicate {field} across sets: {values.most_common(1)}")
    return Dataset(old.notes, sorted(cases, key=lambda c: c.id))


def separate(dev: Dataset, challenge: Dataset):
    """Mask shared evidence sets and close textual neighbors, including questions with different labels."""
    filtered = independent_training(dev, challenge)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    mat = vectorizer.fit_transform([case.question for case in dev.cases])
    evaluation = vectorizer.transform([case.question for case in challenge.cases])
    near = (mat @ evaluation.T).toarray().max(axis=1)
    blocked = {pair for case in challenge.cases for pair in combinations(sorted(case.evidence), 2)}
    survivors = [
        case
        for case in filtered.cases
        if blocked.isdisjoint(combinations(sorted(case.evidence), 2))
    ]
    omit = {case.id for case, score in zip(dev.cases, near, strict=True) if score >= 0.50}
    pool = [c for c in survivors if c.id not in omit]
    if not pool:
        raise ValueError("No eligible training questions")
    return Dataset(dev.notes, pool), {
        "same_evidence": len(dev.cases) - len(filtered.cases),
        "additional_shared_pairs": len(filtered.cases) - len(survivors),
        "additional_near_duplicates": len(survivors) - len(pool),
        "max_similarity": round(float(np.max(near)), 5),
    }
