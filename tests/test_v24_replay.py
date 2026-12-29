"""Release checks including the exact overlap of both model comparison groups."""

import json
import shutil
from pathlib import Path

import pytest

from cloudsec_rag.v22.suite import export_jsonl, file_hash
from cloudsec_rag.v23.engine import Engine
from cloudsec_rag.v23.models import read_jsonl
from cloudsec_rag.v24.assessment import checked_output, contexts
from cloudsec_rag.v24.generate import packets, plan, prompt, protocol
from cloudsec_rag.v24.supplement import assistant_records, export_assistant
from cloudsec_rag.v24.web import KEYWORDS, html, payload

DATA = Path(__file__).resolve().parents[1] / "data"
FOLDER = DATA / "v24"
OUTPUT = FOLDER / "generated"


@pytest.fixture(scope="module")
def engine():
    return Engine(DATA)


def test_planned_groups_and_inputs(engine):
    cfg = protocol(DATA)
    items, groups = contexts(DATA, engine)
    assert len(items) == 30
    assert len(list(plan(DATA, "qwen4"))) == 30
    assert len(list(plan(DATA, "qwen15"))) == 12
    assert packets(DATA)[:12] == read_jsonl(DATA / "v23/generation/packets.jsonl")
    for name, expected in (("paired", 9), ("transfer", 10)):
        cases = groups[name]
        assert {c.id for c in cases} == set(cfg["groups"][name])
        assert (
            sum(set(c.evidence) <= {n["id"] for n in items[c.id]["context"]} for c in cases)
            == expected
        )
        assert {c.scope: sum(d.scope == c.scope for d in cases) for c in cases} == {
            "aws": 4,
            "azure": 4,
            "gcp": 4,
        }
        assert sum(len(c.evidence) == 3 for c in cases) == 6
        assert not set(cfg["groups"]["examples"]).intersection(c.id for c in cases)


def test_prompt_is_input_only():
    cfg = protocol(DATA)
    item = packets(DATA)[0]
    text = prompt(item, cfg)
    assert item["question"] in text and cfg["instruction"] in text and item["id"] not in text
    with pytest.raises(ValueError):
        prompt(item | {"reference": "example"}, cfg)
    with pytest.raises(ValueError):
        prompt(item | {"context": item["context"][:4]}, cfg)
    changed = item["context"][0] | {"required": True}
    with pytest.raises(ValueError):
        prompt(item | {"context": [changed, *item["context"][1:]]}, cfg)


def test_assistant_queue_matching(tmp_path):
    folder = tmp_path / "jobs"
    export_assistant(DATA, folder)
    for i in range(2):
        jobs = read_jsonl(folder / f"queue{i}.jsonl")
        votes = read_jsonl(FOLDER / f"assistant/answers{i}.jsonl")
        assert len(jobs) == 15 and all(set(j) == {"key", "notes", "question"} for j in jobs)
        assert {r["key"] for r in votes} == {j["key"] for j in jobs}
    shutil.copytree(FOLDER / "assistant", folder, dirs_exist_ok=True)
    assert len(assistant_records(DATA, folder)) == 30
    export_jsonl(folder / "answers1.jsonl", votes[:-1] + [votes[0]])
    with pytest.raises(ValueError):
        assistant_records(DATA, folder)


@pytest.mark.parametrize("change", ["id", "usage", "binding", "count", "time"])
def test_response_drift(tmp_path, change):
    rows = read_jsonl(OUTPUT / "qwen4.jsonl")
    if change == "id":
        rows[0], rows[1] = rows[1], rows[0]
    elif change == "usage":
        rows[0]["tokens"]["total_tokens"] += 1
    elif change == "binding":
        rows[0]["binding"] = "wrong-input"
    elif change == "count":
        rows.pop()
    elif change == "time":
        rows[0]["seconds"] = -1
    export_jsonl(tmp_path / "qwen4.jsonl", rows)
    with pytest.raises(ValueError):
        checked_output(DATA, tmp_path, "qwen4")


def test_app_payload_and_reviews(engine):
    body = payload(DATA, engine, "offline")
    assert [len(g["cases"]) for g in body["experiment"]["groups"]] == [12, 12]
    for group in body["experiment"]["groups"]:
        assert len(group["models"]) == 3
        for i, m in enumerate(group["models"]):
            answers = [ticket["answers"][i] for ticket in group["cases"]]
            assert all(a["name"] == m["name"] and len(a["reviews"]) == 2 for a in answers)
            assert sum(a["passed"] for a in answers) == m["passes"]
            assert sum(a["formatted"] for a in answers) == m["formatted"]
    for example in body["examples"]:
        reply = example["answer"]
        assert reply["ranked"] == example["results"]["5"]["ranked"]
        assert bool(reply["text"]) == reply["visible"]
        assert bool(reply["reason"]) != reply["visible"]
    assert len(body["examples"]) == 6
    assert file_hash(KEYWORDS) == json.loads((FOLDER / "browser.json").read_text())["js_sha256"]
    marker = "</script><script>untrusted</script>"
    body["examples"][0]["answer"]["text"] = marker
    page = html(body)
    assert marker not in page and "__KEYWORD_SOURCE__" not in page and "__APP_DATA__" not in page
    assert KEYWORDS.read_text().removeprefix("export ") in page
    assert json.loads(page.split('id="payload">', 1)[1].split("</script>", 1)[0]) == body
