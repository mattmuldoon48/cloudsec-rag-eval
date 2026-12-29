"""Build a new static site directory from a verified CloudSecRAG V2.5 export."""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
from pathlib import Path

from _bootstrap import PROJECT_ROOT

RUN = PROJECT_ROOT / "reports/runs/v25"
META = '<meta http-equiv="Content-Security-Policy" content="{}">'


def expected_export() -> str:
    # Rebuild from project data so an edited HTML file or a live server page
    # cannot add content to the public bundle.
    from cloudsec_rag.v23.engine import Engine
    from cloudsec_rag.v25 import web

    data = PROJECT_ROOT / "data"
    return web.html(web.payload(data, Engine(data), "offline"))


def inline_hash(page: str, tag: str) -> str:
    blocks = re.findall(f"<{tag}>(.*?)</{tag}>", page, flags=re.DOTALL)
    if len(blocks) != 1 or not blocks[0].strip():
        raise ValueError(f"Expected one inline {tag} block")
    raw = hashlib.sha256(blocks[0].encode("utf-8")).digest()
    return "'sha256-" + base64.b64encode(raw).decode("ascii") + "'"


def bundle(source: Path, output: Path) -> None:
    for path in (source, output):
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError("Use direct paths without symlinks")
    if output.exists():
        raise ValueError("Choose a new output directory")
    if not source.is_file():
        raise ValueError("Missing offline export. Run scripts/app_v25.py --export first.")
    page = expected_export()
    if source.read_text(encoding="utf-8") != page:
        raise ValueError("Rebuild the offline export with scripts/app_v25.py --export")

    seal(page, output)


def seal(page: str, output: Path) -> None:
    """Add the inline hashes to an already verified export."""
    policy = (
        f"default-src 'none'; script-src {inline_hash(page, 'script')}; "
        f"style-src {inline_hash(page, 'style')}; connect-src 'none'; "
        "base-uri 'none'; form-action 'none'; object-src 'none'"
    )
    index, count = re.subn(META.format('[^"]*'), META.format(policy), page)
    if count != 1:
        raise ValueError("Expected one HTML content security policy")
    headers = f"""/*
  Cache-Control: public, max-age=0, must-revalidate
  Content-Security-Policy: {policy}; frame-ancestors 'none'
  X-Content-Type-Options: nosniff
  X-Frame-Options: DENY
  Referrer-Policy: no-referrer
  Permissions-Policy: camera=(), microphone=(), geolocation=()
"""
    # Only these two files belong in the public site. Never copy the run directory.
    output.mkdir(parents=True, exist_ok=False)
    for name, contents in (("_headers", headers), ("index.html", index)):
        with (output / name).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RUN / "app.html")
    parser.add_argument("--out", type=Path, default=RUN / "site")
    args = parser.parse_args()
    try:
        bundle(args.input, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("Created index.html and _headers. No files were uploaded.")


if __name__ == "__main__":
    main()
