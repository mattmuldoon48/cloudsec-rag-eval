"""Export anonymous V2.2 review batches or validate and bind both sets of votes."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v22.blinding import export_reviews, import_reviews

ROOT = _bootstrap.PROJECT_ROOT


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="For each 1a.jsonl through 6b.jsonl, return votes1a.jsonl through votes6b.jsonl "
        "alongside the inputs. Write one JSON object per tag with tag, grade, supported "
        "(boolean) and reason. Keep unblinded records separate.",
    )
    p.add_argument("action", choices=["export", "import"])
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v22", help="Generation run")
    p.add_argument("--blind", required=True, type=Path, help="Review folder, new for export")
    p.add_argument("--records", type=Path, help="New folder for replay_v22.py --records")
    args = p.parse_args()
    if (args.action == "import") != (args.records is not None):
        p.error("--records is required for import and unavailable for export")
    try:
        if args.action == "export":
            export_reviews(args.data, args.out, args.blind)
            print(f"Exported 12 blinded batches and rubric to {args.blind}")
        else:
            import_reviews(args.data, args.out, args.blind, args.records)
            print(f"Bound 360 votes to 180 responses in {args.records}")
    except (ValueError, TypeError, OSError, KeyError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
