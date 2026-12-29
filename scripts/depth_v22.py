"""Measure post hoc context depth from a completed V2.2 run and its two vector caches."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v22.depth import run

ROOT = _bootstrap.PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/indexes/v22")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "reports/runs/v22",
        help="Read retrieval.json and write depth.json in this directory",
    )
    args = parser.parse_args()
    try:
        result = run(args.data, args.cache, args.out)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Post hoc retrieval coverage and context size in words")
    for split, report in result["reports"].items():
        for row in report["metrics"]:
            print(
                f"{split:8s} {row['method']:6s} @{row['k']:2d}  "
                f"{row['complete']}/{row['count']} complete, "
                f"{row['recall']:.1%} mean recall, {row['mean_words']:.2f} mean words"
            )


if __name__ == "__main__":
    main()
