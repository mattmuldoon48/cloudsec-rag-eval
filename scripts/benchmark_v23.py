"""Score the fixed and adaptive policies on identical hybrid rankings."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v23.engine import Engine, benchmark
from cloudsec_rag.v23.transfer import transfer

ROOT = _bootstrap.PROJECT_ROOT
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--model", type=Path, default=ROOT / "data/indexes/minilm")
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v23")
    p.add_argument("--time", action="store_true")
    a = p.parse_args()
    engine = Engine(a.data, a.model if a.time else None)
    summary = benchmark(engine, a.out, timed=a.time, extra=transfer(a.data, engine))
    for split, methods in summary.items():
        for name, r in methods.items():
            print(
                f"{split:10s} {name:8s} {r['complete']}/{r['count']} complete   {r['recall']:.1%} recall   {r['mean_words']:.1f} mean words"
            )
