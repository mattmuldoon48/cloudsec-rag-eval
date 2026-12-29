"""Export the static V2.6 app or start a loopback server with optional generation."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v23.engine import Engine
from cloudsec_rag.v26.web import html, payload, serve

ROOT = _bootstrap.PROJECT_ROOT


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path)
    p.add_argument("--encoder", type=Path, default=ROOT / "data/indexes/minilm")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--enable-live", action="store_true")
    p.add_argument("--provider", choices=("gguf", "structured", "ollama", "openai"))
    p.add_argument("--model")
    p.add_argument("--models", type=Path, default=ROOT / "data/indexes/v25-models")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--allow-remote", action="store_true")
    args = p.parse_args(argv)
    if not 0 <= args.port <= 65535 or not 1 <= args.threads <= 128:
        p.error("Invalid port or thread count")
    if args.enable_live and args.export:
        p.error("A static site cannot enable live generation")
    if bool(args.provider) != args.enable_live:
        p.error("Use --enable-live and --provider together")
    if args.allow_remote != (args.provider == "openai"):
        p.error("--allow-remote is required only for OpenAI")
    if (args.model is not None) != (args.provider in ("ollama", "openai")):
        p.error("Specify --model only for Ollama and OpenAI")
    return args


def provider_for(args):
    if not args.enable_live:
        return None
    if args.provider == "structured":
        from cloudsec_rag.v26.structured import StructuredQwen

        return StructuredQwen(ROOT / "data", args.models, args.threads)
    if args.provider == "gguf":
        from cloudsec_rag.v25.gguf import LocalQwen

        return LocalQwen(ROOT / "data", args.models, args.threads)
    from cloudsec_rag.v25.providers import Ollama, OpenAIResponses

    if args.provider == "ollama":
        return Ollama(args.model)
    if args.provider == "openai" and args.allow_remote:
        return OpenAIResponses(args.model)
    raise ValueError("Unknown provider or missing permission")


if __name__ == "__main__":
    args = options()
    data = ROOT / "data"
    try:
        if args.export:
            page = html(payload(data, Engine(data), "offline"))
            args.export.parent.mkdir(exist_ok=True, parents=True)
            args.export.write_text(page, encoding="utf-8", newline="\n")
            print(args.export)
        else:
            serve(data, args.encoder, args.port, provider_for(args))
    except (OSError, ImportError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
