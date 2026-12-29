"""Fetch a pinned model package with npm. Only copy verified ONNX and tokenizer data."""

import argparse
import hashlib
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import _bootstrap

from cloudsec_rag.v2.semantic import FILES, verify_model

PACKAGE = "@xcidos/genesis-memory-model@0.1.0-alpha.1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=_bootstrap.PROJECT_ROOT / "data/indexes/minilm")
    parser.add_argument("--archive", type=Path, help="Use a local npm .tgz instead of downloading")
    args = parser.parse_args()
    if args.out.exists():
        verify_model(args.out)
        print(f"Verified existing model in {args.out}")
        return
    with tempfile.TemporaryDirectory() as tmp:
        archive = args.archive
        if archive is None:
            npm = shutil.which("npm")
            if not npm:
                parser.error("Install npm or provide --archive")
            subprocess.run([npm, "pack", "--ignore-scripts", PACKAGE], cwd=tmp, check=True)
            (archive,) = Path(tmp).glob("*.tgz")
        staged = Path(tmp) / "checked"
        with tarfile.open(archive, "r:gz") as file:
            for name, expected in FILES.items():
                member = file.getmember("package/" + name)
                if not member.isfile() or not 0 < member.size < 110_000_000:
                    parser.error(f"Invalid model file {name}")
                contents = file.extractfile(member).read()
                if hashlib.sha256(contents).hexdigest() != expected:
                    parser.error(f"Model checksum mismatch for {name}")
                dest = staged / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(contents)
        shutil.copytree(staged, args.out)
        print(f"Model ready in {args.out}")


if __name__ == "__main__":
    main()
