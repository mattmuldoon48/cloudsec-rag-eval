"""Exercise the actual offline search code against known and transfer tickets."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import _bootstrap

from cloudsec_rag.v2.experiment import save
from cloudsec_rag.v22.suite import check, digest, file_hash
from cloudsec_rag.v23.engine import Engine
from cloudsec_rag.v23.transfer import transfer

ROOT = _bootstrap.PROJECT_ROOT


def run(engine, more, folder):
    folder.mkdir(parents=True, exist_ok=True)
    module = ROOT / "src/cloudsec_rag/v24/keywords.mjs"
    report = {"js_sha256": file_hash(module), "corpus": engine.corpus, "groups": {}}
    with tempfile.TemporaryDirectory() as temp:
        inputs = Path(temp) / "cases.json"
        for group, cases in (("existing", engine.tickets), ("transfer", more)):
            sample = [
                {"id": c.id, "question": c.question, "required": sorted(c.evidence)} for c in cases
            ]
            save(inputs, {"notes": [vars(n) for n in engine.notes], "cases": sample})
            output = subprocess.run(
                ["node", str(ROOT / "scripts/keywords_v24.mjs"), "--input", str(inputs)],
                text=True,
                capture_output=True,
                check=True,
                timeout=90,
            )
            result = json.loads(output.stdout)
            for mode, row in result.items():
                details = row.pop("rows")
                check(
                    [{k: r[k] for k in ("id", "question", "required")} for r in details] == sample,
                    "Missing or mismatched browser cases",
                )
                check(
                    sum(set(r["required"]) <= set(r["ranked"]) for r in details) == row["complete"],
                    "Inconsistent count",
                )
                row["ranked_sha256"] = digest(details)
                save(folder / f"{group}-{mode}.json", details)
                print(
                    group,
                    mode,
                    row["complete"],
                    "/",
                    len(details),
                    "complete",
                    round(row["mean_words"], 1),
                    "words",
                )
            report["groups"][group] = result
    save(folder / "summary.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v24/browser")
    p.add_argument(
        "--check",
        action="store_true",
        help="Check every ranking against the released browser baseline",
    )
    args = p.parse_args()
    try:
        engine = Engine(ROOT / "data")
        result = run(engine, transfer(ROOT / "data", engine)[0], args.out)
        if args.check:
            check(
                result == json.loads((ROOT / "data/v24/browser.json").read_text(encoding="utf-8")),
                "Browser benchmark drifted",
            )
    except subprocess.CalledProcessError as e:
        p.error(e.stderr[-400:])
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        p.error(str(e))
