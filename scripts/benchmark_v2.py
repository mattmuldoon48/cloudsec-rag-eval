"""Run the local V2 benchmark from a repo checkout."""

import argparse
import json
from pathlib import Path

import _bootstrap

from cloudsec_rag.v2.benchmark import evaluate, render_html, write_candidates
from cloudsec_rag.v2.dataset import export_v1, independent_training, load_dataset


def main():
    parser = argparse.ArgumentParser(description="Compare retrieval methods offline. No API calls.")
    parser.add_argument("--data", type=Path, default=_bootstrap.PROJECT_ROOT / "data/v2")
    parser.add_argument("--out", type=Path, default=_bootstrap.PROJECT_ROOT / "reports/runs/v2")
    parser.add_argument("--k", type=int, nargs="+", default=[3, 5], help="Retrieval depths")
    parser.add_argument(
        "--challenge", action="store_true", help="Also evaluate separate support-ticket questions"
    )
    parser.add_argument("--validate-only", action="store_true", help="Check dataset and stop")
    parser.add_argument("--lexical-only", action="store_true", help="Skip supervised training")
    parser.add_argument(
        "--export-v1",
        type=Path,
        metavar="NEW_DIR",
        help="Write isolated notes, manifest and eval compatible with V1",
    )
    args = parser.parse_args()
    try:
        data = load_dataset(args.data)
        print(f"{len(data.notes)} source notes | {len(data.cases)} questions | {data.fingerprint}")
        challenge = None
        if args.challenge:
            extra = load_dataset(args.data, challenge=True)
            eligible = independent_training(data, extra)
            print(
                f"Challenge: {len(extra.cases)} questions | {len(eligible.cases)} eligible training prompts"
            )
        if args.validate_only:
            return
        report = evaluate(data, args.k, supervised=not args.lexical_only)
        if args.challenge:
            challenge = evaluate(extra, args.k, supervised=not args.lexical_only, development=data)
        if args.export_v1:
            export_v1(data, args.export_v1)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if challenge is not None:
            (args.out / "challenge.json").write_text(
                json.dumps(challenge, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        (args.out / "report.html").write_text(render_html(report, challenge), encoding="utf-8")
        queue = args.out / f"review-{data.fingerprint[:12]}-k{max(args.k)}.jsonl"
        if queue.exists():
            print(f"Preserving existing review queue: {queue.name}")
        else:
            write_candidates(report, queue)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for current in (report, challenge):
        if current is not None:
            print(current["split"].upper())
            print_table(current)
    print(f"Saved report and review queue in {args.out}")


def print_table(report):
    print("Method      k    Complete      Recall      nDCG")
    for row in report["metrics"]:
        if row["group"] == "all":
            hits = f"{row['complete']}/{row['count']}"
            print(
                f"{row['method']:10} {row['k']:>2} {hits:>11} {row['recall']:>11.2%} {row['ndcg']:>9.4f}"
            )


if __name__ == "__main__":
    main()
