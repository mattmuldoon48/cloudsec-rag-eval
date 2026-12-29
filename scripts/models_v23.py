"""Run an optional local instruction model on the fixed 12-ticket comparison."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v23.models import run

ROOT = _bootstrap.PROJECT_ROOT

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["qwen15", "qwen4"])
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--v22", type=Path, default=ROOT / "reports/runs/v22")
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v23")
    p.add_argument("--models", type=Path, default=ROOT / "data/indexes/v23-models")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    try:
        run(a.data, a.v22, a.out, a.models, a.model, a.threads)
    except (OSError, ImportError, ValueError) as e:
        p.error(str(e))
