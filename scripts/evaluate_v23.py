"""Export two anonymous review queues or verify the saved answer grades."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v2.experiment import save
from cloudsec_rag.v23.models import evaluate, export_jobs, records

ROOT = _bootstrap.PROJECT_ROOT
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--v22", type=Path, default=ROOT / "reports/runs/v22")
    p.add_argument("--records", type=Path)
    p.add_argument("--votes", type=Path)
    p.add_argument("--export", type=Path, help="Create a new folder with review queues and exit")
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v23/generation.json")
    args = p.parse_args()
    try:
        source = args.records or args.data / "v23/generation"
        entries = records(args.data, args.v22, source)
        if args.export:
            export_jobs(args.data, entries, args.export)
        else:
            report = evaluate(entries, args.votes or source)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            save(args.out, report)
            for name, r in report["models"].items():
                print(
                    f"{name:10s} {r['both_correct_supported']}/{r['count']} fully correct and supported by both reviewers"
                )
    except (OSError, ValueError, KeyError, TypeError) as e:
        p.error(str(e))
