"""Preview or explicitly run the 216 paired V2.6 inputs on a chosen provider."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import PROJECT_ROOT

from cloudsec_rag.v22.suite import check, digest
from cloudsec_rag.v23.engine import Engine
from cloudsec_rag.v25.providers import Ollama, OpenAIResponses
from cloudsec_rag.v26.packets import batches, inputs, read_json, read_rows

DATA = PROJECT_ROOT / "data"


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--provider", required=True, choices=("ollama", "openai"))
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--execute", action="store_true", help="Allow generation. The default makes no requests."
    )
    p.add_argument(
        "--allow-remote",
        action="store_true",
        help="Permit sending prompts to OpenAI. Charges may apply.",
    )
    p.add_argument(
        "--max-calls",
        type=int,
        default=1,
        help="Upper bound for this invocation, including after a resume.",
    )
    args = p.parse_args(argv)
    if args.allow_remote != (args.provider == "openai" and args.execute):
        p.error("--allow-remote is required only when executing OpenAI requests")
    if not 1 <= args.max_calls <= 216:
        p.error("--max-calls must be between 1 and 216")
    return args


def run(args, jobs, instruction, provider):
    out = args.out
    spec = {
        "provider": args.provider,
        "model": provider.name,
        "max_output_tokens": 320,
        "inputs_sha256": digest([jobs, instruction]),
    }
    manifest = out / "run.json"
    if any(p.is_symlink() for p in (out, *out.absolute().parents)):
        raise ValueError("Choose a direct run directory")
    if out.exists():
        valid = {"run.json", *(f"a{i}.jsonl" for i in range(len(jobs)))}
        check(
            out.is_dir()
            and all(f.name in valid and f.is_file() and not f.is_symlink() for f in out.iterdir()),
            "Unexpected files in run directory",
        )
        check(
            manifest.is_file() and read_json(manifest) == spec,
            "Incomplete or mismatched run identity",
        )
    pending = []
    for i, group in enumerate(jobs):
        path = out / f"a{i}.jsonl"
        rows = read_rows(path) if path.exists() else []
        check(len(rows) <= len(group), "Unexpected extra records")
        for row, job in zip(rows, group, strict=False):
            check(
                isinstance(row, dict)
                and set(row) == {"key", "answer"}
                and row["key"] == job["key"]
                and isinstance(row["answer"], str)
                and row["answer"].strip(),
                "Unusable partial run",
            )
        pending.extend((path, item) for item in group[len(rows) :])
    allowed = min(len(pending), args.max_calls)
    print(
        json.dumps(
            {
                "pending": len(pending),
                "request_limit": allowed if args.execute else 0,
                "max_output_tokens_per_request": spec["max_output_tokens"],
                "dry_run": not args.execute,
            }
        )
    )
    if not args.execute or not allowed:
        return
    if not out.exists():
        out.mkdir(parents=True)
        with manifest.open("x", encoding="utf-8") as f:
            json.dump(spec, f, indent=2)
    for i, (path, item) in enumerate(pending[:allowed], 1):
        answer = provider.complete(instruction, item["input"], spec["max_output_tokens"])
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": item["key"], "answer": answer}, ensure_ascii=False) + "\n")
        print(f"Saved {i}/{allowed}", flush=True)


if __name__ == "__main__":
    args = options()
    try:
        provider = (Ollama if args.provider == "ollama" else OpenAIResponses)(args.model)
        source = inputs(DATA, Engine(DATA))
        jobs, _ = batches(*source)
        run(args, jobs, source[2], provider)
    except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc)) from None
