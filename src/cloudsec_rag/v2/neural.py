"""Train a small pointwise relevance head over a fixed semantic and lexical feature space."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .dataset import Dataset
from .semantic import FEATURES

SEED = 410
PAIRS_PER_QUESTION = 16
SHORTLIST = 20


def sample_pairs(targets: np.ndarray, hybrid: np.ndarray):
    """Include all labeled notes, six draws from below the shortlist and the hardest remaining hits."""
    if targets.shape != hybrid.shape or targets.shape[1] < SHORTLIST + 10:
        raise ValueError("Pair sampling requires aligned rows and at least 30 notes")
    rng = np.random.default_rng(SEED)
    rows = []
    for i, order in enumerate(np.argsort(-hybrid, axis=1, kind="stable")):
        positives = np.flatnonzero(targets[i])
        if not 1 <= len(positives) <= 4:
            raise ValueError("Each training row must require one to four notes")
        pool = order[SHORTLIST:]
        pool = pool[~targets[i, pool]]
        easy = rng.choice(pool, 6, replace=False)
        top = order[:SHORTLIST]
        top = top[~targets[i, top]]
        hard = top[: PAIRS_PER_QUESTION - len(easy) - len(positives)]
        for group, ids in enumerate((positives, easy, hard)):
            rows.extend((i, int(doc), group) for doc in ids)
    return np.asarray(rows, dtype=int)


def write_pairs(data: Dataset, pairs: np.ndarray, path: Path):
    """Persist compact references, with explicit provenance for automatically mined negatives."""
    seen = set()
    with path.open("w", encoding="utf-8") as f:
        for i, j, group in pairs:
            case = data.cases[i]
            doc_id = data.notes[j].id
            if (i, j) in seen or (doc_id in case.evidence) != (group == 0):
                raise ValueError("Duplicate or inconsistent query-note pair")
            seen.add((i, j))
            row = {
                "question_id": case.id,
                "note_id": doc_id,
                "listed": int(group == 0),
                "source": ("reference", "random_unlisted", "hard_unlisted")[group],
            }
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def fit(features, pairs):
    """Warm up on easier pairs, then continue optimizing the same network on hard candidates."""
    i, j, kind = pairs.T
    x = features[i, j]
    y = (kind == 0).astype(int)
    scaler = StandardScaler().fit(x[kind != 2])
    x = scaler.transform(x)
    model = MLPClassifier(
        hidden_layer_sizes=(24, 8),
        activation="relu",
        batch_size=128,
        learning_rate_init=0.002,
        solver="adam",
        random_state=SEED,
        alpha=0.001,
        shuffle=True,
    )
    snapshots = []
    for phase, epochs in ((1, 6), (2, 9)):
        keep = (kind == 0) | (kind == phase)
        for _ in range(epochs):
            model.partial_fit(x[keep], y[keep], classes=np.array([0, 1]))
        weights = {"mean": scaler.mean_, "scale": scaler.scale_, "features": np.array(FEATURES)}
        for layer, (w, b) in enumerate(zip(model.coefs_, model.intercepts_, strict=True)):
            weights[f"w{layer}"] = w.copy()
            weights[f"b{layer}"] = b.copy()
        snapshots.append(weights)
    return snapshots


def logits(features, weights):
    if list(weights["features"]) != list(FEATURES):
        raise ValueError("Model feature order mismatch")
    z = (features - weights["mean"]) / weights["scale"]
    for layer in range(3):
        z = z @ weights[f"w{layer}"] + weights[f"b{layer}"]
        if layer != 2:
            z = np.maximum(z, 0)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite relevance score")
    return z[..., 0]


def rerank(hybrid, features, weights):
    """Only rerank the first 20 hybrid candidates. Keep the untouched tail in its initial order."""
    order = np.argsort(-hybrid, axis=1, kind="stable")
    first = order[:, :SHORTLIST]
    top = np.take_along_axis(features, first[..., None], axis=1)
    scores = logits(top, weights)
    pos = np.argsort(-scores, axis=1, kind="stable")
    order[:, :SHORTLIST] = np.take_along_axis(first, pos, axis=1)
    return order
