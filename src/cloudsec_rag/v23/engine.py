"""One ranking and depth policy for the evaluation CLI and live application."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ..v2.dataset import Dataset
from ..v2.experiment import save
from ..v2.semantic import Index, MiniLM, passages, retrieval
from ..v22.suite import check
from .adaptive import DEPTHS, features, lengths, risks, select, setup
from .gate import SCHEMA, compare


class Engine:
    def __init__(self, data: Path, model: Path | None = None):
        ds, db, _, _ = setup(data)
        self.notes = ds.notes
        self.tickets = ds.cases
        self.corpus = Dataset(self.notes, []).fingerprint
        self.policy = json.loads((data / "v23/policy.json").read_text(encoding="utf-8"))
        check(self.policy["corpus"] == self.corpus, "Unexpected ranking corpus")
        self.threshold = self.policy["calibration"]["threshold"]
        self.index = Index(self.notes)
        self.sizes = lengths(self.notes)
        self.vectors = db[: -len(self.tickets)]
        self.test_vectors = db[-len(self.tickets) :]
        self.lines = [passages(n) for n in self.notes]
        self.offset = np.cumsum([0] + list(map(len, self.lines)))
        self.encoder = MiniLM(model) if model else None

    def rank(self, queries, query_vectors):
        check(len(queries) == len(query_vectors), "Query vectors missing")
        with threadpool_limits(limits=1):
            scores, x, sentences = retrieval(
                self.notes, queries, np.vstack([self.vectors, query_vectors]), self.index
            )
            ids, values = features(queries, scores, x)
            return ids, select(risks(values, self.policy), self.threshold), sentences

    def render(self, q, ranked, chosen, sentences, depth):
        check(depth in ("adaptive", "5", "10"), "Choose adaptive, 5 or 10 notes")
        k = int(chosen) if depth == "adaptive" else int(depth)
        note_ids = ranked[:k]
        extracts = []
        for i in note_ids[:3]:
            start, end = self.offset[i : i + 2]
            line = int(sentences[start:end].argmax())
            extracts.append({"id": self.notes[i].id, "text": self.lines[i][line]})
        if depth != "adaptive":
            reason = f"Fixed search returns the first {k} hybrid matches."
        elif k == 5:
            reason = "The score pattern met the stopping rule at five notes."
        elif k == 15:
            reason = "The shorter lists did not meet the stopping rule. Showing the 15-note limit."
        else:
            reason = f"The first five results left more uncertainty. The score pattern met the stopping rule at {k}."
        return {
            "question": q,
            "depth": k,
            "reason": reason,
            "words": int(self.sizes[note_ids].sum()),
            "ranked": [self.notes[i].id for i in note_ids],
            "extracts": extracts,
        }

    def search(self, question, depth="adaptive"):
        check(
            isinstance(question, str)
            and 0 < len(question.strip()) <= 1000
            and len(question) <= 1000,
            "Enter a question of 1 to 1,000 characters",
        )
        check(depth in ("adaptive", "5", "10"), "Choose adaptive, 5 or 10 notes")
        check(self.encoder is not None, "Initialize the encoder for live search")
        q = question.strip()
        vec = self.encoder.encode([q])
        ranked, chosen, sentences = self.rank([q], vec)
        return self.render(q, ranked[0], chosen[0], sentences[0], depth)

    def batch(self, cases, query_vectors, split):
        rank, selected, _ = self.rank([c.question for c in cases], query_vectors)
        reports = {}
        # Fixed 11 is an exploratory comparison at a similar word budget.
        # It is never available to the fitted decision rule.
        for name in ["adaptive", *map(str, sorted((*DEPTHS, 11)))]:
            entries = []
            for i, c in enumerate(cases):
                k = int(selected[i]) if name == "adaptive" else int(name)
                order = rank[i, :k]
                entries.append(
                    {
                        "id": c.id,
                        "question": c.question,
                        "required": sorted(c.evidence),
                        "ranked": [self.notes[j].id for j in order],
                        "words": int(self.sizes[order].sum()),
                    }
                )
            reports[name] = {
                "schema": SCHEMA,
                "method": "hybrid-" + name,
                "corpus": self.corpus,
                "split": split,
                "rows": entries,
            }
        return reports


def score_runs(runs):
    summaries = {}
    for name, run in runs.items():
        report = compare(runs["5"], run)
        rows = run["rows"]
        summaries[name] = {
            **report["candidate"],
            "recovered_vs_5": report["gained"],
            "lost_vs_5": report["lost"],
            "depth_counts": {
                str(k): n for k, n in sorted(Counter(len(row["ranked"]) for row in rows).items())
            },
        }
    return summaries


def benchmark(engine, out, *, timed=False, extra=None):
    cases = engine.tickets
    runs = engine.batch(cases, engine.test_vectors, "original+v22")
    out.mkdir(parents=True, exist_ok=True)
    for name, run in runs.items():
        save(out / (name + ".json"), run)
    stats = {"overall": score_runs(runs)}
    for key, prefix in (("original", "challenge_"), ("v22", "fresh_")):
        subset = {
            k: r | {"rows": [x for x in r["rows"] if x["id"].startswith(prefix)]}
            for k, r in runs.items()
        }
        stats[key] = score_runs(subset)
    if extra is not None:
        more, vec = extra
        extra_runs = engine.batch(more, vec, "transfer")
        stats["transfer"] = score_runs(extra_runs)
        for name, run in extra_runs.items():
            save(out / ("transfer-" + name + ".json"), run)
    save(out / "summary.json", stats)
    if timed:
        engine.search("How can I review cloud governance?")
        live = []
        for row in runs["adaptive"]["rows"]:
            start = time.perf_counter()
            result = engine.search(row["question"])
            ms = (time.perf_counter() - start) * 1000
            check(
                result["ranked"] == row["ranked"] and result["words"] == row["words"],
                f"Live and offline rankings differ on {row['id']}",
            )
            live.append(row | {"latency_ms": round(ms, 4), "cost_usd": 0.0})
        save(out / "timed.json", runs["adaptive"] | {"rows": live})
    return stats
