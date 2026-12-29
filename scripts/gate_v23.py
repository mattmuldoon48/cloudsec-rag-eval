"""Require comparable V2.3 tickets and fail on paired regressions or exceeded budgets."""

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from cloudsec_rag.v23.gate import compare, load_run


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--max-lost", type=int, default=0, help="Maximum previously complete tickets lost"
    )
    parser.add_argument(
        "--max-recall-drop",
        type=float,
        default=0,
        help="Maximum absolute drop in mean recall (0 to 1)",
    )
    parser.add_argument(
        "--max-answer-lost", type=int, default=0, help="Maximum previously correct answers lost"
    )
    parser.add_argument(
        "--require-answers", action="store_true", help="Require complete answer labels in both runs"
    )
    parser.add_argument(
        "--max-p95-ms", type=float, help="Candidate latency p95 ceiling in milliseconds"
    )
    parser.add_argument(
        "--max-mean-cost-usd", type=float, help="Candidate mean USD cost per query ceiling"
    )
    parser.add_argument(
        "--max-mean-words", type=float, help="Candidate mean context word count ceiling"
    )
    parser.add_argument(
        "--max-p95-increase-ms",
        type=float,
        help="Maximum increase in p95 latency relative to baseline in milliseconds",
    )
    parser.add_argument(
        "--max-mean-cost-increase-usd",
        type=float,
        help="Maximum increase in mean USD cost per query relative to baseline",
    )
    parser.add_argument("--json", action="store_true", help="Print a machine-readable report")
    args = parser.parse_args()
    try:
        report = compare(
            load_run(args.baseline),
            load_run(args.candidate),
            max_lost=args.max_lost,
            max_recall_drop=args.max_recall_drop,
            max_answer_lost=args.max_answer_lost,
            require_answers=args.require_answers,
            max_p95_ms=args.max_p95_ms,
            max_mean_cost_usd=args.max_mean_cost_usd,
            max_mean_words=args.max_mean_words,
            max_p95_increase_ms=args.max_p95_increase_ms,
            max_mean_cost_increase_usd=args.max_mean_cost_increase_usd,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        for name in ("baseline", "candidate"):
            scores = report[name]
            print(
                f"{name} ({scores['method']})   {scores['complete']}/{scores['count']} complete   "
                f"{scores['recall']:.2%} recall   {scores['mean_words']:.2f} mean words"
            )
            for field in ("p95_ms", "mean_cost_usd", "answer_correct"):
                if scores[field] is not None:
                    print(f"  {field} = {scores[field]}")
        for key in ("lost", "gained", "recall_decreased", "answer_lost", "answer_gained"):
            if report[key]:
                print(f"{key}   {', '.join(report[key])}")
        for reason in report["failures"]:
            print(f"  - {reason}")
        print("PASS" if report["passed"] else "FAIL")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
