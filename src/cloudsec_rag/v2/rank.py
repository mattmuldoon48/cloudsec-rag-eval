"""Deterministic word, character, fusion and supervised ranking on whole notes."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import Dataset


def tokens(text: str) -> list[str]:
    return [
        term
        for term in re.findall(r"[a-z0-9]+", text.casefold())
        if term not in ENGLISH_STOP_WORDS and len(term) > 1
    ]


def bm25(corpus: list[str], queries: list[str]) -> np.ndarray:
    docs = [Counter(tokens(t)) for t in corpus]
    length = np.array([sum(doc.values()) for doc in docs])
    mean = length.mean() or 1
    k1, b = 1.2, 0.75
    normalization = k1 * (1 - b + b * length / mean)
    freq = Counter(term for doc in docs for term in doc)
    output = np.zeros((len(queries), len(docs)))
    for i, query in enumerate(queries):
        for term in sorted(set(tokens(query)) & freq.keys()):
            idf = math.log1p((len(docs) - freq[term] + 0.5) / (freq[term] + 0.5))
            tf = np.array([doc[term] for doc in docs])
            output[i] += idf * tf * (1 + k1) / (tf + normalization)
    return output


def _cosine(corpus, queries, **kwargs):
    vectorizer = TfidfVectorizer(sublinear_tf=True, **kwargs)
    docs = vectorizer.fit_transform(corpus)
    return (vectorizer.transform(queries) @ docs.T).toarray()


def _reciprocal_rank(scores, constant=60):
    """Give tied scores the same contribution. No lexical match earns no votes."""
    ranks = np.zeros_like(scores, dtype=float)
    for i, row in enumerate(scores):
        ordered = np.sort(-row)
        rank = 1 + np.searchsorted(ordered, -row)
        ranks[i] = np.where(row > 0, 1.0 / (constant + rank), 0.0)
    return ranks


def lexical_scores(texts: list[str], queries: list[str]) -> dict[str, np.ndarray]:
    scores = {
        "bm25": bm25(texts, queries),
        "word": _cosine(texts, queries, analyzer="word", ngram_range=(1, 2), stop_words="english"),
        "char": _cosine(texts, queries, analyzer="char_wb", ngram_range=(3, 5)),
    }
    scores["rrf"] = sum(_reciprocal_rank(s) for s in scores.values())
    return scores


def fold_ids(data: Dataset, count: int = 5) -> np.ndarray:
    groups = [case.group for case in data.cases]
    if len(set(groups)) < count:
        raise ValueError(f"Need at least {count} distinct evidence sets for grouped evaluation")
    folds = np.full(len(groups), -1, dtype=int)
    for fold, (_, validation) in enumerate(GroupKFold(count).split(groups, groups=groups)):
        folds[validation] = fold
    return folds


def _features(data, scores, queries):
    titles = _cosine([note.title for note in data.notes], queries, stop_words="english")
    return np.stack([scores["bm25"], scores["word"], scores["char"], titles], axis=2)


def _fit_predict(train, labels, test):
    if len(np.unique(labels)) != 2:
        raise ValueError("Training needs both relevant and unlisted notes")
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", solver="lbfgs", random_state=0, max_iter=500),
    )
    model.fit(train.reshape(-1, train.shape[-1]), labels.ravel())
    pred = model.decision_function(test.reshape(-1, test.shape[-1]))
    return pred.reshape(test.shape[:2])


def _targets(data: Dataset):
    return np.array([[n.id in case.evidence for n in data.notes] for case in data.cases])


def rankings(data: Dataset, max_k: int, supervised=True, training: Dataset | None = None):
    queries = [case.question for case in data.cases]
    texts = [f"{n.title}\n{n.text}" for n in data.notes]
    scores = lexical_scores(texts, queries)
    folds = None
    if supervised:
        features = _features(data, scores, queries)
        if training is None:
            folds = fold_ids(data)
            labels = _targets(data)
            predictions = np.zeros(labels.shape, dtype=float)
            for fold in sorted(set(folds)):
                train = folds != fold
                predictions[~train] = _fit_predict(features[train], labels[train], features[~train])
        else:
            train_q = [case.question for case in training.cases]
            train_x = _features(training, lexical_scores(texts, train_q), train_q)
            predictions = _fit_predict(train_x, _targets(training), features)
        scores["learned"] = predictions
    # Equal scores retain the canonical input order (ascending note IDs).
    return {
        name: [
            [data.notes[j].id for j in order[:max_k]]
            for order in np.argsort(-values, axis=1, kind="stable")
        ]
        for name, values in scores.items()
    }, folds
