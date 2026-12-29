"""Download optional pinned GGUF weights, or verify files already supplied locally."""

import argparse
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

import _bootstrap

from cloudsec_rag.v22.suite import check
from cloudsec_rag.v23.models import protocol, verify

ROOT = _bootstrap.PROJECT_ROOT


def setup(name, folder, verify_only):
    spec = protocol(ROOT / "data")["models"][name]
    path = folder / f"{name}.gguf"
    if path.exists() or verify_only:
        verify(path, spec)
        return path
    check(spec["url"].startswith("https://huggingface.co/"), "Expected pinned Hugging Face URL")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        candidate = Path(tmp) / "checkpoint.gguf"
        with urlopen(spec["url"], timeout=120) as stream, candidate.open("xb") as sink:
            check(stream.geturl().startswith("https://"), "Insecure redirect")
            while block := stream.read(1024 * 1024):
                check(sink.tell() + len(block) <= spec["size"], "Download larger than expected")
                sink.write(block)
        verify(candidate, spec)
        os.link(candidate, path)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=("qwen15", "qwen4"))
    p.add_argument("--folder", type=Path, default=ROOT / "data/indexes/v23-models")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    try:
        for name in args.models:
            print("Verified", setup(name, args.folder, args.verify_only))
    except (OSError, ValueError) as err:
        p.error(str(err))
