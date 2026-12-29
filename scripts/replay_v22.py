"""Verify and replay the saved answer audit against matching retrieval and depth reports."""

import argparse
import json
from pathlib import Path

import _bootstrap

from cloudsec_rag.v22.assessment import evaluate

ROOT = _bootstrap.PROJECT_ROOT

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v22")
    p.add_argument("--records", type=Path, help="Override the frozen response and review directory")
    args = p.parse_args()
    try:
        scores = evaluate(args.data, args.out, args.records or args.data / "v22/reviews")
        print(json.dumps(scores, indent=2))
    except (ValueError, OSError, KeyError) as e:
        p.error(str(e))
