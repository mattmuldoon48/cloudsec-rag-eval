"""Generate answers from the frozen V2.4 packets with a local instruction model."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v24.generate import generate

ROOT = _bootstrap.PROJECT_ROOT

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("qwen4", "qwen15"))
    p.add_argument("--models", type=Path, default=ROOT / "data/indexes/v23-models")
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v24/generated")
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    try:
        generate(ROOT / "data", args.model, args.models, args.out, args.threads)
    except (OSError, ValueError, ImportError) as err:
        p.error(str(err))
