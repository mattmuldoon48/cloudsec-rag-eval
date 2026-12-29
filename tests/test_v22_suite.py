import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cloudsec_rag.v2.dataset import Dataset, Note
from cloudsec_rag.v22.generate import MODELS, binding, generate, prompt, verify
from cloudsec_rag.v22.suite import (
    digest,
    export_jsonl,
    fresh_cases,
    load,
    notes_for,
    verified_packets,
)

ROOT = Path(__file__).resolve().parents[1] / "data"


def test_frozen_transfer_is_disjoint():
    original, fresh, _, protocol, audit = load(ROOT)
    assert len(original.notes) == 102 and len(fresh.notes) == 555
    assert len(original.cases) == len(fresh.cases) == 60
    assert audit["new_notes"] == 453 and audit["previous_prompts"] == 1060
    assert len({n.url for n in fresh.notes}) == 555
    assert len({n.title for n in fresh.notes}) == 555
    required = {n for c in fresh.cases for n in c.evidence}
    assert len(required) == 150 and required.isdisjoint(n.id for n in original.notes)
    assert audit["max_char_similarity"] < 0.50
    assert protocol["generation"]["models"] == list(MODELS)


def test_duplicate_pages_and_invented_evidence_fail(tmp_path):
    folder = tmp_path / "sources"
    folder.mkdir()
    note = Note("aws_v22_sample", "title", "some body", "https://docs.aws.amazon.com/example")
    spec = {"sources": {"providers": ["aws"], "minimum_total": 1}, "fresh_per_provider": {"2": 1}}
    export_jsonl(
        folder / "aws.jsonl",
        [vars(note), dict(vars(note), id="aws_v22_second", text="more", url=note.url + "?new")],
    )
    with pytest.raises(ValueError, match="Duplicate source"):
        notes_for(Dataset([], []), tmp_path, spec)
    export_jsonl(
        folder / "aws.jsonl",
        [dict(vars(note), url="https://docs.aws.amazon.com.example.org/other")],
    )
    with pytest.raises(ValueError, match="Bad source"):
        notes_for(Dataset([], []), tmp_path, spec)
    (tmp_path / "tickets").mkdir()
    c = {
        "id": "fresh_aws_001",
        "question": "How?",
        "answer": "Thus.",
        "evidence": {note.id: "invented", "aws_old": "first"},
    }
    export_jsonl(tmp_path / "tickets/aws.jsonl", [c])
    with pytest.raises(ValueError, match="missing span"):
        fresh_cases(tmp_path, {note.id: note}, [], spec)


def fake_packet():
    return {
        "id": "fresh_aws_001",
        "question": "Can I use the service?",
        "context": [
            {"id": f"internal_{k}", "title": f"Note {k}", "text": "Short excerpt"}
            for k in range(1, 6)
        ],
    }


def test_generator_boundary_and_model_integrity(tmp_path):
    packet = fake_packet()
    for name in MODELS:
        raw = prompt(name, packet)
        assert "fresh_aws" not in raw and "internal_" not in raw
        assert raw.count("Short excerpt") == 5 and packet["question"] in raw
        with pytest.raises(ValueError):
            prompt(name, packet | {"answer": "secret"})
        with pytest.raises(ValueError):
            prompt(name, packet | {"context": packet["context"][:4]})
        path = tmp_path / f"{name}.gguf"
        path.write_bytes(b"corrupted")
        with pytest.raises(ValueError, match="Wrong model"):
            verify(name, path)
    assert binding("qwen", packet, {}) != binding("tinyllama", packet, {})
    assert binding("qwen", packet, {}) != binding(
        "qwen", packet | {"context": packet["context"][::-1]}, {}
    )


def test_frozen_packet_validation(tmp_path):
    data = tmp_path / "v22"
    data.mkdir()
    p = fake_packet()
    protocol = {
        "generation": {"k": 5},
        "sources": {"providers": ["aws"]},
        "fresh_per_provider": {"2": 1},
    }
    (data / "protocol.json").write_text(json.dumps(protocol))
    (data / "splits.json").write_text(json.dumps({"fresh": "key"}))
    row = {
        "id": p["id"],
        "question": p["question"],
        "rankings": {"hybrid": [x["id"] for x in p["context"]]},
    }
    report = {"dataset": "key", "results": [row], "notes": {n["id"]: n for n in p["context"]}}
    run = {
        "reports": {"fresh": report},
        "protocol": protocol,
        "checks": {"packets_sha256": digest([p])},
    }
    (tmp_path / "retrieval.json").write_text(json.dumps(run))
    export_jsonl(tmp_path / "packets.jsonl", [p])
    assert verified_packets(tmp_path, tmp_path)[0] == [p]
    for cases in ([], [p, p], [p | {"question": "changed"}]):
        export_jsonl(tmp_path / "packets.jsonl", cases)
        with pytest.raises(ValueError):
            verified_packets(tmp_path, tmp_path)


def test_resume_only_for_matching_outputs(tmp_path, monkeypatch):
    import sys

    import cloudsec_rag.v22.generate as generator

    calls = []

    class Fake:
        def __init__(self, **kwargs):
            pass

        def tokenize(self, *args, **kwargs):
            return [1, 2, 3]

        def reset(self):
            pass

        def create_completion(self, **kwargs):
            calls.append(kwargs)
            return {"choices": [{"text": "Sample [1]", "finish_reason": "stop"}], "usage": {}}

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Fake, __version__="test"))
    monkeypatch.setattr(generator, "verify", lambda *a: None)
    items = [fake_packet()]
    dest = tmp_path / "out.jsonl"
    settings = {"seed": 410, "models": ["qwen"], "max_tokens": 160, "temperature": 0}
    generate("qwen", tmp_path, items, settings, dest, 2)
    generate("qwen", tmp_path, items, settings, dest, 2)
    assert len(calls) == 1 and calls[0]["temperature"] == 0
    with pytest.raises(ValueError, match="Stale generation"):
        generate("qwen", tmp_path, items, settings | {"max_tokens": 120}, dest, 2)
