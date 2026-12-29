"""Search V2.2 source notes offline with local MiniLM and cached expanded vectors."""

import argparse
import json
from pathlib import Path

import _bootstrap

from cloudsec_rag.v22.search import search

ROOT = _bootstrap.PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--method", choices=("hybrid", "tuned"), default="hybrid")
    parser.add_argument("--k", type=int, default=5, help="Number of notes, 1–20 (default 5)")
    parser.add_argument("--json", action="store_true", help="Print a JSON array of ranked notes")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--model", type=Path, default=ROOT / "data/indexes/minilm")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/indexes/v22")
    args = parser.parse_args()
    try:
        notes = search(
            args.question,
            data=args.data,
            cache=args.cache / "expanded.npz",
            model=args.model,
            method=args.method,
            k=args.k,
        )
    except (ImportError, KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(notes, ensure_ascii=False, indent=2))
    else:
        for n in notes:
            print(f"[{n['rank']}] {n['title']} ({n['id']})\n{n['text']}\n{n['url']}\n")


if __name__ == "__main__":
    main()
