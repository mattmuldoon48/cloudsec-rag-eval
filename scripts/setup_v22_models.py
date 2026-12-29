"""Assemble pinned GGUF files from data-only npm artifacts. No lifecycle scripts."""

import argparse
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import _bootstrap

from cloudsec_rag.v22.generate import MODELS, verify
from cloudsec_rag.v22.suite import check


def setup(name, root, local=None):
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{name}.gguf"
    if target.exists():
        verify(name, target)
        return
    spec = MODELS[name]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        candidate = Path(tmp) / "model.gguf"
        with candidate.open("wb") as stream:
            for package in spec["packages"]:
                filename = package.replace("@", "-") + ".tgz"
                if local is None:
                    npm = shutil.which("npm")
                    check(npm, "Install npm or provide --archives")
                    subprocess.run([npm, "pack", "--ignore-scripts", package], cwd=tmp, check=True)
                archive = (local or Path(tmp)) / filename
                with tarfile.open(archive, "r:gz") as t:
                    m = t.getmember(spec["member"])
                    check(
                        m.isfile() and 0 < m.size <= spec["bytes"] - stream.tell(),
                        "Unexpected model part",
                    )
                    with t.extractfile(m) as src:
                        shutil.copyfileobj(src, stream)
        verify(name, candidate)
        candidate.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=_bootstrap.PROJECT_ROOT / "data/indexes/v22-models")
    p.add_argument(
        "--archives", type=Path, help="Read local npm .tgz archives with their original filenames"
    )
    p.add_argument("--only", choices=MODELS)
    args = p.parse_args()
    for name in [args.only] if args.only else MODELS:
        setup(name, args.out, args.archives)
        print("Verified", name)
