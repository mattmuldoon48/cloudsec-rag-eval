"""Create blind comparison queues or replay graded model responses."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v2.experiment import save
from cloudsec_rag.v23.engine import Engine
from cloudsec_rag.v23.models import export_jobs
from cloudsec_rag.v24.assessment import PAIRS, analyze, contexts, entries_for
from cloudsec_rag.v24.examples import export_examples
from cloudsec_rag.v24.supplement import export_assistant

ROOT = _bootstrap.PROJECT_ROOT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/v24/generated")
    parser.add_argument("--votes", type=Path, default=ROOT / "data/v24/votes")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/runs/v24")
    parser.add_argument(
        "--export", type=Path, help="Create a new folder with anonymous grading queues"
    )
    parser.add_argument(
        "--group",
        choices=[*PAIRS, "examples", "assistant"],
        help="Export a single finished comparison",
    )
    args = parser.parse_args()
    data = ROOT / "data"
    try:
        engine = Engine(data)
        if args.export:
            inputs = contexts(data, engine)
            for group in [args.group] if args.group else [*PAIRS, "examples"]:
                if group == "assistant":
                    export_assistant(data, args.export / group)
                    continue
                if group == "examples":
                    export_examples(data, args.source, args.export / group)
                    continue
                entries = entries_for(data, args.source, group, inputs, partial=bool(args.group))
                export_jobs(data, entries, args.export / group)
                print("Created", args.export / group)
        elif args.group:
            parser.error("--group requires --export")
        else:
            results, runs, _ = analyze(data, args.source, args.votes, engine)
            args.out.mkdir(exist_ok=True, parents=True)
            save(args.out / "comparison.json", results)
            for group, values in results.items():
                for run in runs[group]:
                    save(args.out / f"{group}-{run['method']}.json", run)
                for name, m in values["models"].items():
                    print(
                        group,
                        name,
                        m["both_correct_supported"],
                        "of",
                        m["count"],
                        "correct and supported,",
                        m["both_correct_supported_and_cited"],
                        "with complete citations",
                    )
                print(
                    "Paired gains",
                    values["paired"]["answer_gained"],
                    "losses",
                    values["paired"]["answer_lost"],
                )
    except (ValueError, KeyError, TypeError, ImportError, OSError) as exc:
        parser.error(str(exc))
