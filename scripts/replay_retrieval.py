"""Recompute retrieval results from saved rankings without any API calls."""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from cloudsec_rag.compare_runs import replay_retrieval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report", type=Path, help="Saved run JSON with ranked document IDs"
    )
    parser.add_argument(
        "--k", type=int, required=True, help="Number of saved chunks to keep"
    )
    args = parser.parse_args()
    try:
        stats = replay_retrieval(args.report, args.k)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    checks = stats["avoidance_checks"]
    passed = checks - len(stats["avoided_hits"])
    print(f"Retrieval replay at k={args.k} over {stats['questions']} questions")
    print(f"  recall@k: {stats['retrieval_recall_at_k']:.4f}")
    print(f"  incomplete retrieval: {', '.join(stats['missed_questions']) or 'none'}")
    print(
        "  avoided-document checks:",
        f"{passed}/{checks} passed" if checks else "none configured",
    )
    for qid, docs in stats["avoided_hits"].items():
        print(f"  {qid}: {', '.join(docs)}")


if __name__ == "__main__":
    main()
