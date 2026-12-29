"""Learn when to stop adding context, using development questions only."""

from __future__ import annotations

import json
from inspect import signature
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ..v2.dataset import Dataset
from ..v2.expanded import expanded, separate
from ..v2.experiment import save
from ..v2.rank import fold_ids, tokens
from ..v2.semantic import embeddings, encoder_inputs, retrieval
from ..v22.suite import check, file_hash, load

DEPTHS = (5, 8, 10, 15)
FEATURES = (
    "query_terms",
    "unique_terms",
    "top_dense",
    "top_word",
    "top_bm25",
    "hybrid_1",
    "hybrid_2",
    "hybrid_3",
    "hybrid_5",
    "hybrid_8",
    "hybrid_10",
    "hybrid_15",
    "lead_gap",
    "tail_gap",
    "dense_agreement",
    "lexical_agreement",
    "top_sentence",
)


def setup(data):
    protocol = json.loads((data / "v23/protocol.json").read_text(encoding="utf-8"))["retrieval"]
    path = data / "v23/evaluation-vectors.npz"
    check(file_hash(path) == protocol["embedding_sha256"], "V2.3 vector snapshot changed")
    old, fresh, _, _, _ = load(data)
    tests = Dataset(fresh.notes, old.cases + fresh.cases)
    strings = encoder_inputs(tests.notes, [c.question for c in tests.cases])
    db = embeddings(strings, cache=path)
    check(tuple(protocol["depths"]) == DEPTHS, "Depth schedule changed")
    return tests, db, protocol, old


def lengths(notes):
    return np.array([len(n.title.split()) + len(n.text.split()) for n in notes])


def features(queries, scores, x):
    """Only query text, document features and score distributions enter the router."""
    rank = np.argsort(-scores["hybrid"], axis=1, kind="stable")[:, : DEPTHS[-1]]
    check(rank.shape[1] == DEPTHS[-1], "Need 15 or more notes")
    selected = np.take_along_axis(scores["hybrid"], rank, axis=1)
    top = rank[:, :5]

    def overlap(name):
        ids = np.argsort(-scores[name], axis=1, kind="stable")[:, :5]
        return (ids[:, :, None] == top[:, None, :]).any(axis=2).sum(axis=1)

    terms = [tokens(q) for q in queries]
    feats = np.column_stack(
        [
            [len(t) for t in terms],
            [len(set(t)) for t in terms],
            scores["dense"].max(axis=1),
            scores["word"].max(axis=1),
            scores["bm25"].max(axis=1),
            *[selected[:, i - 1] for i in (1, 2, 3, 5, 8, 10, 15)],
            selected[:, 0] - selected[:, 1],
            selected[:, 4] - selected[:, 5],
            overlap("dense"),
            overlap("rrf"),
            x[:, :, 5].max(axis=1),
        ]
    )
    check(
        feats.shape == (len(queries), len(FEATURES)) and np.isfinite(feats).all(),
        "Invalid routing features",
    )
    return rank, feats


def fit(x, needed):
    scaler = StandardScaler().fit(x)
    norm = scaler.transform(x)
    models = []
    for k in DEPTHS[:-1]:
        regularization = (
            {"alpha": 10.0} if "alpha" in signature(LogisticRegression).parameters else {"C": 0.1}
        )
        clf = LogisticRegression(solver="lbfgs", max_iter=500, random_state=410, **regularization)
        clf.fit(norm, needed > k)
        models.append([float(clf.intercept_[0]), *clf.coef_[0].tolist()])
    return {
        "features": list(FEATURES),
        "center": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "models": models,
    }


def risks(x, weights):
    check(list(FEATURES) == weights["features"], "Unexpected routing feature order")
    norm = (x - np.asarray(weights["center"])) / np.asarray(weights["scale"])
    coefs = np.asarray(weights["models"])
    raw = norm @ coefs[:, 1:].T + coefs[:, 0]
    check(raw.shape == (len(x), 3) and np.isfinite(raw).all(), "Bad risk values")
    return np.minimum.accumulate(1 / (1 + np.exp(-np.clip(raw, -40, 40))), axis=1)


def select(risk, threshold):
    check(
        0 <= threshold <= 1 and risk.ndim == 2 and risk.shape[1] == 3 and np.isfinite(risk).all(),
        "Invalid risk or threshold",
    )
    passed = np.column_stack([risk <= threshold, np.ones(len(risk), dtype=bool)])
    return np.asarray(DEPTHS)[np.argmax(passed, axis=1)]


def first_complete(data, ranks):
    out = []
    for row, c in zip(ranks, data.cases, strict=True):
        positions = {data.notes[j].id: i for i, j in enumerate(row, 1)}
        out.append(max(positions.get(doc, DEPTHS[-1] + 1) for doc in c.evidence))
    return np.asarray(out)


def calibrate(risk, needed, words, target):
    recoverable = int((needed <= DEPTHS[-1]).sum())
    check(recoverable > 0 and 0 < target <= 1, "Invalid development target")
    # Raising the risk threshold only removes context. Prefer the lowest
    # threshold giving the same cost in order to make ties reproducible.
    best = None
    for threshold in np.arange(0.0, 1.001, 0.001):
        k = select(risk, float(threshold))
        covered = int((needed <= k).sum())
        if covered < target * recoverable:
            break
        cost = int(words[np.arange(len(k)), k - 1].sum())
        if best is None or cost < best["total_words"]:
            best = {
                "threshold": round(float(threshold), 3),
                "recoverable": recoverable,
                "complete": covered,
                "total_words": cost,
                "depth_counts": {str(i): int(np.sum(k == i)) for i in DEPTHS},
            }
    check(best is not None, "No feasible threshold")
    return best


def train(data: Path, cache: Path, model: Path, dest: Path):
    tests, db, protocol, old = setup(data)
    dev = expanded(data / "v2")
    eligible, _ = separate(dev, old)
    ids = {c.id for c in eligible.cases}
    check(
        len(ids) == 661 and not ids.intersection(c.id for c in tests.cases),
        "Unexpected training pool",
    )
    # Reuse the validated V2.1 question vectors. Neither set of test query
    # vectors nor either set of test answer labels enters fitting.
    old_text = encoder_inputs(dev.notes, [c.question for c in dev.cases + old.cases])
    all_vec = embeddings(old_text, folder=model, cache=cache)
    start = len(all_vec) - len(dev.cases) - len(old.cases)
    use = [i + start for i, c in enumerate(dev.cases) if c.id in ids]
    texts = [c.question for c in eligible.cases]
    vectors = np.vstack([db[: -len(tests.cases)], all_vec[use]])
    with threadpool_limits(limits=1):
        scores, x, _ = retrieval(tests.notes, texts, vectors)
        rank, f = features(texts, scores, x)
        needed = first_complete(Dataset(tests.notes, eligible.cases), rank)
        folds = fold_ids(eligible, protocol["folds"])
        oof = np.empty((len(f), 3))
        for fold in sorted(set(folds)):
            mask = folds == fold
            oof[mask] = risks(f[mask], fit(f[~mask], needed[~mask]))
        words = lengths(tests.notes)[rank].cumsum(axis=1)
        calibration = calibrate(oof, needed, words, protocol["target_retained"])
        weights = fit(f, needed)
    weights.update(
        {
            "calibration": calibration,
            "train": eligible.fingerprint,
            "train_count": len(eligible.cases),
            "corpus": Dataset(tests.notes, []).fingerprint,
        }
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    save(dest, weights)
    return calibration
