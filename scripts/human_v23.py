"""Export a self-contained review form or import explicitly attested decisions."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v23.human import build_queue, export_form, import_decisions, read_json

ROOT = _bootstrap.PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    export = commands.add_parser("export", help="Build a blank offline review queue")
    accept = commands.add_parser("import", help="Validate a downloaded review JSON file")
    for p in (export, accept):
        p.add_argument("--data", type=Path, default=ROOT / "data")
        p.add_argument("--retrieval", type=Path, default=ROOT / "reports/runs/v22/retrieval.json")
    export.add_argument("--html", type=Path, default=ROOT / "reports/runs/v23/review.html")
    accept.add_argument("--decisions", type=Path, required=True)
    accept.add_argument(
        "--out", type=Path, required=True, help="New directory for this reviewer and revision"
    )
    args = parser.parse_args()
    try:
        queue = build_queue(args.data, args.retrieval)
        if args.action == "export":
            export_form(queue, args.html)
            print(f"Created {args.html} with {len(queue['tickets'])} tickets, no judgments.")
        else:
            summary = import_decisions(queue, read_json(args.decisions), args.out)
            print(
                f"Reviewed {summary['reviewed']}/{summary['total']}, verified {summary['verified']}. Saved in {args.out}."
            )
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
