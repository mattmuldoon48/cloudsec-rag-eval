"""Run semantic retrieval, hybrid search and neural reranking. All inference is local."""

import argparse
import json
from pathlib import Path

import _bootstrap

from cloudsec_rag.v2.dataset import load_dataset
from cloudsec_rag.v2.experiment import Search, run

ROOT = _bootstrap.PROJECT_ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/v2")
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v21")
    p.add_argument("--model", type=Path, default=ROOT / "data/indexes/minilm")
    p.add_argument("--cache", type=Path, default=ROOT / "data/indexes/v21-vectors.npz")
    p.add_argument("--time", action="store_true", help="Measure each ticket with a local model")
    p.add_argument("--ask", help="Search with a saved ranker and local MiniLM instead of training")
    args = p.parse_args()
    try:
        if args.ask is not None:
            search = Search(load_dataset(args.data).notes, args.model, args.out)
            print(json.dumps(search.ask(args.ask), indent=2, ensure_ascii=False))
            return
        a, b = run(args.data, args.out, args.model, args.cache, timed=args.time)
        print("Training", b["training"])
        for r in (a, b):
            print(r["split"].upper(), len(r["results"]), "questions", len(r["notes"]), "notes")
            for v in r["metrics"]:
                if v["group"] == "all":
                    print(
                        f"{v['method']:9s} k={v['k']}   complete {v['complete']}/{v['count']}   recall {v['recall']:.2%}   nDCG {v['ndcg']:.3f}"
                    )
        print("Report:", args.out / "report.html")
    except (OSError, ValueError, ImportError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
