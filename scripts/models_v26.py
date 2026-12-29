"""Run the evidence-first structured 9B experiment on all 12 matched tickets."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v26.structured import checked, run

ROOT = _bootstrap.PROJECT_ROOT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "data/indexes/v25-models")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "reports/runs/v26/generated/structured.jsonl"
    )
    parser.add_argument("--threads", type=int, choices=[8], default=8)
    args = parser.parse_args()
    try:
        run(ROOT / "data", args.models, args.out, args.threads)
        checked(ROOT / "data", args.out)
        print("Verified all 12 structured records.")
    except (OSError, ImportError, RuntimeError, TypeError, KeyError, ValueError) as exc:
        parser.error(str(exc))
