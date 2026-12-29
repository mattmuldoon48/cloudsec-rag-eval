"""Exercise the real checkout without an API key or live network."""

import json
import subprocess
import sys
from pathlib import Path


def test_offline_cli(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/benchmark_v2.py"
    args = [sys.executable, str(script), "--challenge", "--out", str(tmp_path)]
    subprocess.run(args, check=True, cwd=tmp_path)
    dev = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    held = json.loads((tmp_path / "challenge.json").read_text(encoding="utf-8"))
    assert len(dev["results"]) >= 300 and len(held["results"]) >= 60
    assert held["training"]["questions"] <= len(dev["results"])
    assert all(len(r["rankings"]) == 5 for r in held["results"])
    assert all(r["fold"] is None for r in held["results"])
    assert all(len(r["evidence"]) > 1 for r in held["results"])
    assert held["dataset"] != dev["dataset"]
    assert (tmp_path / "report.html").is_file()
    (queue,) = tmp_path.glob("review-*.jsonl")
    rows = [json.loads(line) for line in queue.read_text(encoding="utf-8").splitlines()]
    assert {r["question_id"] for r in rows} <= {r["id"] for r in dev["results"]}
    queue.write_text("local review", encoding="utf-8")
    subprocess.run(args + ["--lexical-only"], check=True, cwd=tmp_path)
    assert queue.read_text(encoding="utf-8") == "local review"
    assert (
        "learned"
        not in json.loads((tmp_path / "challenge.json").read_text())["results"][0]["rankings"]
    )
    invalid = subprocess.run(
        args + ["--k", "0"], capture_output=True, text=True, check=False, cwd=tmp_path
    )
    assert invalid.returncode == 2 and "Cutoffs" in invalid.stderr
