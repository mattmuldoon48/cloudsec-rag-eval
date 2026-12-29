"""Join frozen AI answer reviews to their matching benchmark, without model calls."""

import argparse
import json
from pathlib import Path

import _bootstrap

from cloudsec_rag.v2.answers import audit
from cloudsec_rag.v2.benchmark import render_html
from cloudsec_rag.v2.experiment import save

ROOT = _bootstrap.PROJECT_ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v21")
    p.add_argument("--reviews", type=Path, default=ROOT / "data/v2/reviews/answers.jsonl")
    p.add_argument("--timings", type=Path)
    args = p.parse_args()
    dev, challenge = [
        json.loads((args.out / name).read_text(encoding="utf-8"))
        for name in ("report.json", "challenge.json")
    ]
    results = audit(challenge, args.reviews)
    if args.timings:
        times = json.loads(args.timings.read_text(encoding="utf-8"))
        if times["dataset"] != challenge["dataset"]:
            p.error("Timing and challenge fingerprints differ")
        challenge["timing"] = times
    save(args.out / "reviewed.json", challenge)
    (args.out / "reviewed.html").write_text(render_html(dev, challenge), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
