"""Fit V2.3 depth policy from the original development pool, without evaluating tickets."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v23.adaptive import train

ROOT = _bootstrap.PROJECT_ROOT
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--model", type=Path, default=ROOT / "data/indexes/minilm")
    p.add_argument("--cache", type=Path, default=ROOT / "data/indexes/v21-vectors.npz")
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v23/refit.json")
    a = p.parse_args()
    print(train(a.data, a.cache, a.model, a.out))
