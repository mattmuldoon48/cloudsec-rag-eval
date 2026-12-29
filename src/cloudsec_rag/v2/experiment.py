"""V2.1 training and scoring. Evidence is used as supervision or for evaluation only."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from .benchmark import summarize
from .dataset import Dataset, load_dataset
from .expanded import expanded, separate
from .neural import fit, rerank, sample_pairs, write_pairs
from .rank import _fit_predict, _targets, fold_ids
from .semantic import (
    MODEL,
    Index,
    MiniLM,
    embeddings,
    encoder_inputs,
    passages,
    retrieval,
)


def id_lists(notes, orders):
    return {
        method: [[notes[j].id for j in row[:5]] for row in matrix]
        for method, matrix in orders.items()
    }


def summary(dataset, rankings, split, training=None, folds=None):
    return {
        "schema": "cloudsec-retrieval/v2.1",
        "dataset": dataset.fingerprint,
        "split": split,
        "training": training,
        "cutoffs": [3, 5],
        "notes": {n.id: asdict(n) for n in dataset.notes},
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__, "encoder": MODEL},
        "metrics": summarize(dataset, rankings, [3, 5]),
        "results": [
            {
                **asdict(row),
                "scope": row.scope,
                "fold": None if folds is None else int(folds[i]),
                "rankings": {name: doc_lists[i] for name, doc_lists in rankings.items()},
            }
            for i, row in enumerate(dataset.cases)
        ],
    }


def _fit_head(x, targets, scores):
    pairs = sample_pairs(targets, scores)
    return fit(x, pairs), pairs


def benchmark(dev: Dataset, challenge: Dataset, vectors, output: Path):
    training, exclusions = separate(dev, challenge)
    notes = dev.notes
    count = len(dev.cases)
    all_cases = dev.cases + challenge.cases
    scores, x, _ = retrieval(notes, [case.question for case in all_cases], vectors)
    hybrid = scores["hybrid"]
    order = {name: np.argsort(-values, axis=1, kind="stable") for name, values in scores.items()}
    for name in ("learned", "warm", "tuned"):
        order[name] = np.full_like(order["hybrid"], -1)
    folds = fold_ids(dev)
    labels = _targets(dev)
    # The development rankings are out-of-fold. The challenge is scored with one separate head.
    for fold in sorted(set(folds)):
        fit_rows = np.flatnonzero(folds != fold)
        held = np.flatnonzero(folds == fold)
        baseline = _fit_predict(x[fit_rows, :, :4], labels[fit_rows], x[held, :, :4])
        order["learned"][held] = np.argsort(-baseline, axis=1, kind="stable")
        heads, _ = _fit_head(x[fit_rows], labels[fit_rows], hybrid[fit_rows])
        for name, weights in zip(("warm", "tuned"), heads, strict=True):
            order[name][held] = rerank(hybrid[held], x[held], weights)
    eligible = {c.id for c in training.cases}
    use = [idx for idx, c in enumerate(dev.cases) if c.id in eligible]
    baseline = _fit_predict(x[use, :, :4], labels[use], x[count:, :, :4])
    order["learned"][count:] = np.argsort(-baseline, axis=1, kind="stable")
    heads, pairs = _fit_head(x[use], labels[use], hybrid[use])
    for name, weights in zip(("warm", "tuned"), heads, strict=True):
        order[name][count:] = rerank(hybrid[count:], x[count:], weights)
    output.mkdir(parents=True, exist_ok=True)
    write_pairs(training, pairs, output / "training_pairs.jsonl")
    np.savez_compressed(
        output / "ranker.npz",
        **heads[1],
        train=training.fingerprint,
        corpus=Dataset(notes, []).fingerprint,
    )
    np.savez_compressed(
        output / "corpus.npz",
        vectors=vectors[: -len(all_cases)],
        corpus=Dataset(notes, []).fingerprint,
    )
    info = {
        "fingerprint": training.fingerprint,
        "questions": len(training.cases),
        "pairs": len(pairs),
        "positive": int((pairs[:, 2] == 0).sum()),
        "random_unlisted": int((pairs[:, 2] == 1).sum()),
        "hard_unlisted": int((pairs[:, 2] == 2).sum()),
        **exclusions,
    }
    ranks = id_lists(notes, order)
    dev_report = summary(dev, {m: v[:count] for m, v in ranks.items()}, "development", folds=folds)
    test_report = summary(
        challenge, {m: v[count:] for m, v in ranks.items()}, "challenge", training=info
    )
    return dev_report, test_report


def packet(row, notes):
    """Strict input boundary for external answer review. Never send reference data."""
    return {
        "id": row["id"],
        "question": row["question"],
        "context": [
            {"id": k, "title": notes[k]["title"], "text": notes[k]["text"]}
            for k in row["rankings"]["tuned"]
        ],
    }


def extract(questions, notes, sentence_scores, orders, depth=3):
    """A deterministic fallback answer. Return the best-matching sentence per top note."""
    segments = [passages(n) for n in notes]
    offsets = np.cumsum([0] + [len(s) for s in segments])
    results = []
    for qi, (question, order) in enumerate(zip(questions, orders, strict=True)):
        evidence = []
        for d in order[:depth]:
            source = notes[d]
            index = int(sentence_scores[qi, offsets[d] : offsets[d + 1]].argmax())
            evidence.append({"note": source.id, "text": segments[d][index], "url": source.url})
        results.append({"question": question, "extracts": evidence})
    return results


class Search:
    """Local CPU inference with a pinned encoder, pre-encoded notes and stored numeric weights."""

    def __init__(self, notes, model_dir, artifacts):
        self.encoder = MiniLM(model_dir)
        self.notes = notes
        self.index = Index(notes)
        with (
            np.load(artifacts / "ranker.npz", allow_pickle=False) as w,
            np.load(artifacts / "corpus.npz", allow_pickle=False) as db,
        ):
            fingerprint = Dataset(notes, []).fingerprint
            if str(db["corpus"]) != fingerprint or str(w["corpus"]) != fingerprint:
                raise ValueError("Saved model or embeddings do not match these notes")
            self.weights = dict(w)
            self.db = db["vectors"]

    def ask(self, question):
        if not question.strip():
            raise ValueError("Question cannot be blank")
        vector = self.encoder.encode([question])
        scores, x, parts = retrieval(
            self.notes, [question], np.vstack([self.db, vector]), self.index
        )
        order = rerank(scores["hybrid"], x, self.weights)
        response = extract([question], self.notes, parts, order)[0]
        response["ranked"] = [self.notes[i].id for i in order[0, :5]]
        return response


def measure(search, challenge_report, output):
    """Serial warm-process timing of user-visible retrieval and cited extractions."""
    durations = []
    rows = challenge_report["results"]
    search.ask("How can I preserve snapshots?")
    with (output / "extracts.jsonl").open("w", encoding="utf-8") as f:
        for case in rows:
            start = time.perf_counter()
            result = search.ask(case["question"])
            durations.append((time.perf_counter() - start) * 1000)
            result["id"] = case["id"]
            if result["ranked"] != case["rankings"]["tuned"]:
                raise ValueError("Live and batch rankings differ for " + case["id"])
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    return {
        "dataset": challenge_report["dataset"],
        "queries": len(durations),
        "p50_ms": round(float(np.percentile(durations, 50)), 2),
        "p95_ms": round(float(np.percentile(durations, 95)), 2),
        "model_calls_to_paid_apis": 0,
        "ms": [round(t, 3) for t in durations],
    }


def save(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(root: Path, out: Path, model_dir: Path | None, cache: Path | None, timed=False):
    from .benchmark import render_html

    dev = expanded(root)
    challenge = load_dataset(root, challenge=True)
    if timed and model_dir is None:
        raise ValueError("Timed run needs a local MiniLM directory")
    separate(dev, challenge)
    texts = encoder_inputs(dev.notes, [c.question for c in dev.cases + challenge.cases])
    vectors = embeddings(texts, folder=model_dir, cache=cache)
    with threadpool_limits(limits=1):
        a, b = benchmark(dev, challenge, vectors, out)
        if timed:
            search = Search(dev.notes, model_dir, out)
            timing = measure(search, b, out)
            save(out / "timings.json", timing)
    save(out / "report.json", a)
    save(out / "challenge.json", b)
    (out / "report.html").write_text(render_html(a, b), encoding="utf-8")
    with (out / "packets.jsonl").open("w", encoding="utf-8") as f:
        for row in b["results"]:
            f.write(json.dumps(packet(row, b["notes"]), ensure_ascii=False) + "\n")
    return a, b
