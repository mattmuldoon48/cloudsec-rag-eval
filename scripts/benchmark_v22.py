"""Reproduce frozen transfer retrieval, or generate new answers from a completed run."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v22.generate import MODELS, generate
from cloudsec_rag.v22.suite import run, verified_packets

ROOT = _bootstrap.PROJECT_ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v22")
    p.add_argument("--model", type=Path, default=ROOT / "data/indexes/minilm")
    p.add_argument("--cache", type=Path, default=ROOT / "data/indexes/v22")
    p.add_argument("--generate", choices=MODELS, help="Generate answers from the output packets")
    p.add_argument("--models", type=Path, default=ROOT / "data/indexes/v22-models")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    try:
        if args.generate:
            packets, settings = verified_packets(args.data, args.out)
            generate(
                args.generate,
                args.models,
                packets,
                settings,
                args.out / f"{args.generate}.jsonl",
                args.threads,
            )
        else:
            checks, reports = run(args.data, args.cache, args.model, args.out)
            print(checks)
            for split, r in reports.items():
                print(split, len(r["notes"]), "notes", len(r["results"]), "tickets")
                for m in r["metrics"]:
                    if m["group"] == "all":
                        print(
                            f"{m['method']:7s} @{m['k']} {m['complete']}/{m['count']} complete, mean recall {m['recall']:.1%}"
                        )
    except (ImportError, OSError, ValueError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
