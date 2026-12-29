"""Build and verify the static site and preview an optional AWS upload offline."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from _bootstrap import PROJECT_ROOT
from bundle_v25 import seal
from plan_aws_v25 import FILES, checked_plan

from cloudsec_rag.v23.engine import Engine
from cloudsec_rag.v26 import web


def render():
    data = PROJECT_ROOT / "data"
    return web.html(web.payload(data, Engine(data), "offline"))


def expected(page):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "site"
        seal(page, root)
        return {name: (root / name).read_bytes() for name in FILES}


def prepare(site, verify_only):
    if any(p.is_symlink() for p in (site, *site.absolute().parents)):
        raise ValueError("Use a direct site path")
    if not verify_only and site.exists():
        raise ValueError("Choose a new site directory or pass --verify-only")
    page = render()
    if not verify_only:
        seal(page, site)
    return checked_plan(site, lambda: expected(page))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=PROJECT_ROOT / "reports/runs/v26/site")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--checksum", action="store_true")
    args = parser.parse_args(argv)
    try:
        plan = prepare(args.site, args.verify_only)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(plan["upload"]["checksum_sha256_base64"] if args.checksum else json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
