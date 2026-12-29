"""Review safeguards use tiny fixtures. No judgments on benchmark tickets are supplied."""

import json

import pytest

from cloudsec_rag.v2.dataset import Case
from cloudsec_rag.v23.human import (
    SCHEMA,
    export_form,
    import_decisions,
    read_json,
    sample,
    validate,
)


def test_balanced_selection_and_single_outcome_fallback():
    cases = []
    ranks = {}
    for provider in ("aws", "azure", "gcp"):
        for count in (2, 3):
            for number in range(4):
                identifier = f"{provider}-{count}-{number}"
                evidence = {f"{provider}_{k}": "demo" for k in range(count)}
                cases.append(Case(identifier, "demo", evidence, "demo"))
                ranks[identifier] = [] if provider != "aws" and number == 3 else list(evidence)
    subset = sample(list(reversed(cases)), ranks)
    assert subset == sample(cases, ranks)
    assert len({c.id for c in subset}) == 12
    assert sum(not ranks[c.id] for c in subset) == 4
    for provider in ("aws", "azure", "gcp"):
        assert [len(c.evidence) for c in subset if c.scope == provider] == [2, 2, 3, 3]
    with pytest.raises(ValueError, match="Insufficient"):
        sample(cases[:4], ranks)


@pytest.fixture
def fixture():
    queue = {
        "schema": SCHEMA,
        "dataset": "fixture",
        "queue": "unit-test",
        "tickets": [
            {
                "id": str(i),
                "question": "Sample?",
                "answer": "Draft",
                "sources": [{"id": "a", "excerpt": "A"}, {"id": "b", "excerpt": "B"}],
            }
            for i in range(5)
        ],
    }
    vote = {
        "id": "0",
        "checked": ["a", "b"],
        "decision": "approve",
        "comment": "fixture only",
        "correction": "",
    }
    receipt = {
        "schema": SCHEMA,
        "dataset": "fixture",
        "queue": "unit-test",
        "reviewer": "fixture",
        "exported_at": "2026-01-01T00:00:00.000Z",
        "attested": True,
        "decisions": [vote],
    }
    return queue, receipt


def test_output_preserves_partial_status_and_revisions(tmp_path, fixture):
    queue, receipt = fixture
    row = receipt["decisions"][0]
    receipt["decisions"].extend(
        [
            row | {"id": "1", "decision": "correct", "correction": "Revised"},
            row | {"id": "2", "decision": "flag", "checked": []},
            row | {"id": "3", "decision": "exclude", "checked": ["a"]},
        ]
    )
    out = tmp_path / "new"
    result = import_decisions(queue, receipt, out)
    assert result["reviewed"] == 4 and result["unreviewed"] == ["4"] and result["verified"] == 2
    assert result["counts"] == dict.fromkeys(("approve", "correct", "flag", "exclude"), 1)
    assert read_json(out / "decisions.json") == receipt
    assert read_json(out / "summary.json") == result
    verified = list(map(json.loads, (out / "verified.jsonl").read_text().splitlines()))
    assert [(c["id"], c["answer"]) for c in verified] == [("0", "Draft"), ("1", "Revised")]
    assert verified[1]["evidence"] == {"a": "A", "b": "B"}
    assert queue["tickets"][1]["answer"] == "Draft"
    with pytest.raises(FileExistsError):
        import_decisions(queue, receipt, out)


def test_require_explicit_provenance_and_decisions(tmp_path, fixture):
    queue, receipt = fixture
    out = tmp_path / "invalid"
    for update in [
        {"attested": False},
        {"attested": 1},
        {"reviewer": " "},
        {"exported_at": "2026-01-01"},
        {"queue": "stale"},
        {"dataset": "other"},
        {"schema": "other"},
        {"decisions": []},
        {"decisions": receipt["decisions"] * 2},
        {"approval": True},
    ]:
        with pytest.raises(ValueError):
            import_decisions(queue, receipt | update, out)
        assert not out.exists()
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_json(path)


def test_malformed_or_silent_decisions_fail(fixture):
    queue, receipt = fixture
    row = receipt["decisions"][0]
    for update in [
        {"id": "orphan"},
        {"decision": "pending"},
        {"answer": "forged"},
        {"comment": ""},
        {"checked": ["a"]},
        {"checked": ["a", "b", "b"]},
        {"checked": ["a", "other"]},
        {"correction": "silent change"},
        {"decision": "correct", "correction": "Draft"},
        {"decision": "correct", "correction": "Updated", "checked": []},
    ]:
        with pytest.raises(ValueError):
            validate(queue, receipt | {"decisions": [row | update]})


def test_review_form_escapes_script_boundaries(tmp_path, fixture):
    queue, _ = fixture
    injection = "</script><script>alert(1)</script>"
    queue["tickets"][0]["question"] = injection
    path = tmp_path / "form.html"
    export_form(queue, path)
    html = path.read_text(encoding="utf-8")
    payload = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert injection not in html
    assert json.loads(payload) == queue
    assert "__REVIEW_QUEUE__" not in html
