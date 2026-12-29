"""Plan the static V2.5 release offline. This command never calls AWS."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import tempfile
from pathlib import Path

from _bootstrap import PROJECT_ROOT

SITE = PROJECT_ROOT / "reports/runs/v25/site"
TEMPLATE = Path("infra/aws-v25/site.json")
FILES = {"index.html", "_headers"}


def rebuild() -> dict[str, bytes]:
    """Compare against the project's exact offline build, including its inline hashes."""
    import bundle_v25

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        source = root / "app.html"
        source.write_text(bundle_v25.expected_export(), encoding="utf-8", newline="\n")
        bundle_v25.bundle(source, root / "site")
        return {name: (root / "site" / name).read_bytes() for name in FILES}


def plan(site: Path) -> dict:
    return checked_plan(site, rebuild)


def checked_plan(site: Path, renderer) -> dict:
    """Use the supplied release renderer to verify every byte before planning."""
    site = site.absolute()
    if any(path.is_symlink() for path in (site, *site.parents)) or not site.is_dir():
        raise ValueError("Use the original site directory without symlinks")
    if {p.name for p in site.iterdir()} != FILES:
        raise ValueError("The site must contain exactly index.html and _headers")
    for p in site.iterdir():
        if p.is_symlink() or not p.is_file():
            raise ValueError("Each site entry must be a regular file without symlinks")
    expected = renderer()
    for name, content in expected.items():
        path = site / name
        if path.stat().st_size != len(content) or path.read_bytes() != content:
            raise ValueError(f"{name} differs from the offline build. Rebuild and review the site.")
    index = expected["index.html"]
    checksum = hashlib.sha256(index)
    return {
        "dry_run": True,
        "template": TEMPLATE.as_posix(),
        "template_sha256": hashlib.sha256((PROJECT_ROOT / TEMPLATE).read_bytes()).hexdigest(),
        "bucket_from_stack_output": "SiteBucketName",
        "distribution_from_stack_output": "DistributionId",
        "upload": {
            "key": "index.html",
            "bytes": len(index),
            "sha256": checksum.hexdigest(),
            "checksum_sha256_base64": base64.b64encode(checksum.digest()).decode("ascii"),
            "content_type": "text/html; charset=utf-8",
            "cache_control": "public, max-age=0, s-maxage=300, must-revalidate",
        },
        "invalidate": ["/", "/index.html"],
    }


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--site", type=Path, default=SITE, help="Directory made by bundle_v25.py")
    cli.add_argument("--checksum", action="store_true", help="Print only the checked S3 checksum")
    args = cli.parse_args(argv)
    try:
        preview = plan(args.site)
    except (ValueError, OSError, ImportError) as exc:
        cli.error(str(exc))
    if args.checksum:
        print(preview["upload"]["checksum_sha256_base64"])
    else:
        print(json.dumps(preview, indent=2))


if __name__ == "__main__":
    main()
