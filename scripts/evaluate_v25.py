"""Recreate assistant inputs, export blind review jobs or score completed V2.5 records."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v2.experiment import save
from cloudsec_rag.v23.engine import Engine
from cloudsec_rag.v25.assistant import export_inputs
from cloudsec_rag.v25.packets import additional_inputs
from cloudsec_rag.v25.study import ARMS, cohorts, evaluate, export_reviews

ROOT = _bootstrap.PROJECT_ROOT
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--questions", type=Path, help="New directory for independent assistant assignments"
    )
    action.add_argument("--blind", type=Path, help="New directory for grade queues")
    p.add_argument("--group", choices=ARMS)
    p.add_argument("--records", type=Path, default=ROOT / "data/v25/records")
    p.add_argument("--votes", type=Path, default=ROOT / "data/v25/votes")
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v25")
    args = p.parse_args()
    data = ROOT / "data"
    if args.group and not args.blind:
        p.error("--group requires --blind")
    try:
        engine = Engine(data)
        if args.questions:
            export_inputs(data, additional_inputs(data, engine), args.questions)
        elif args.blind:
            groups = cohorts(data, engine, args.records, [args.group] if args.group else ARMS)
            export_reviews(data, groups, args.blind)
        else:
            report, _ = evaluate(data, engine, args.records, args.votes)
            args.out.mkdir(parents=True, exist_ok=True)
            save(args.out / "study.json", report)
            for group, result in report.items():
                for name, stats in result["models"].items():
                    print(
                        f"{group} {name}: {stats['passed']}/{stats['count']} passed, {stats['cited']} passed with citations, {stats['coverage']} cited every required source overall"
                    )
                print("Gains", result["gained"], "losses", result["lost"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
