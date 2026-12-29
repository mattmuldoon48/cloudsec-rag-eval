"""Start local search, or export a self-contained offline demo."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v23.engine import Engine
from cloudsec_rag.v23.web import html, payload, serve

ROOT = _bootstrap.PROJECT_ROOT
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--model", type=Path, default=ROOT / "data/indexes/minilm")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--export", type=Path, help="Write offline HTML instead of serving")
    args = p.parse_args()
    try:
        if args.export:
            text = html(payload(args.data, Engine(args.data), "offline"))
            args.export.parent.mkdir(exist_ok=True, parents=True)
            args.export.write_text(text, encoding="utf-8")
            print(args.export)
        else:
            serve(args.data, args.model, args.port)
    except (OSError, ValueError, ImportError) as e:
        p.error(str(e))
