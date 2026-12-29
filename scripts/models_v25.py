"""Run the pinned 9B local model on the 12 matched V2.5 packets."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v25.gguf import generate_study

ROOT = _bootstrap.PROJECT_ROOT

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=ROOT / "data/indexes/v25-models")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v25/generated")
    args = p.parse_args()
    try:
        generate_study(ROOT / "data", args.models, args.out, args.threads)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        p.error(str(exc))
