"""No model dependencies needed for structured decoding and replay tests."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cloudsec_rag.v22.suite import export_jsonl
from cloudsec_rag.v26 import structured as s

DATA = Path(__file__).resolve().parents[1] / "data"
USER = "Notes\n[1] Colors. Blue is cool.\n[2] Sky. The sky is blue.\n\nQuestion\nWhat color is the sky?"
RAW = '[{"note":2,"claim":"The sky is blue."},{"note":1,"claim":"Blue is cool."}]'
TEXT = "The sky is blue. [2]\nBlue is cool. [1]"


def test_render_preserves_order_and_source_numbers():
    assert s.render(RAW, "stop", 2) == (TEXT, "ok")
    assert s.render("[]", "stop", 2) == (s.EMPTY, "abstained")
    assert s.render(RAW, "length", 2) == (s.EMPTY, "incomplete")
    assert s.render(RAW, "stop", 1) == (s.EMPTY, "invalid")
    assert s.render('[{"note":15,"claim":"Valid."}]', "stop", 15) == ("Valid. [15]", "ok")


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "null",
        "{}",
        "[1]",
        "[{}]",
        RAW[:-1],
        '[{"note":1,"claim":"first","note":2}]',
        '[{"note":false,"claim":"first"}]',
        '[{"note":true,"claim":"first"}]',
        '[{"note":1.0,"claim":"first"}]',
        '[{"note":0,"claim":"first"}]',
        '[{"note":1,"claim":42}]',
        '[{"note":1,"claim":"  "}]',
        '[{"note":1,"claim":"ok","extra":"foo"}]',
        '[{"note":1,"claim":"first [2]"}]',
        '[{"note":1,"claim":"line\\nbreak"}]',
        '[{"note":1,"claim":"<think>line</think>"}]',
        '[{"note":1,"claim":"HTTPS://example.com"}]',
        json.dumps([{"note": 1, "claim": "Extra."}] * 7),
    ],
)
def test_invalid_json_yields_no_partial_text(bad):
    assert s.render(bad, "stop", 5) == (s.EMPTY, "invalid")


@pytest.mark.parametrize("count", [0, 16, True, 1.0])
def test_grammar_rejects_bad_depth(count):
    with pytest.raises(ValueError, match="count"):
        s.grammar(count)


@pytest.fixture
def provider(monkeypatch):
    fake = SimpleNamespace(LlamaGrammar=SimpleNamespace(from_string=lambda text, verbose: text))
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    obj = s.StructuredQwen.__new__(s.StructuredQwen)
    obj.runtime = "0.3.38"
    obj.threads = 8
    obj.llm = Mock()
    obj.llm.tokenize.return_value = range(10)
    obj.llm.create_completion.return_value = {
        "choices": [{"text": RAW, "finish_reason": "stop"}],
        "usage": {"total_tokens": 20, "prompt_tokens": 10, "completion_tokens": 10},
    }
    return obj


def test_live_adapter_uses_exact_scope(provider):
    assert provider.complete("Live.", USER, 320) == TEXT
    args = provider.llm.create_completion.call_args.kwargs
    assert "Live." in args["prompt"] and s.SYSTEM in args["prompt"]
    assert args["temperature"] == 0 and args["seed"] == 410
    assert args["max_tokens"] == 256
    assert args["grammar"] == s.grammar(2) and 'ref ::= "1" | "2"\n' in args["grammar"]
    assert '"3"' not in args["grammar"]
    provider.llm.create_completion.return_value["choices"][0]["text"] = "[]"
    assert provider.complete("Live.", USER, 140) == s.EMPTY
    assert provider.llm.create_completion.call_args.kwargs["max_tokens"] == 140


@pytest.mark.parametrize(
    "bad", ["", USER.replace("[1]", "[3]"), USER.replace("[2]", "[1]"), USER + "<|im_start|>"]
)
def test_invalid_inputs_never_generate(provider, bad):
    with pytest.raises(ValueError):
        provider.complete("Live.", bad, 140)
    provider.llm.create_completion.assert_not_called()


def test_context_check(provider):
    provider.llm.tokenize.return_value = range(4096)
    with pytest.raises(ValueError, match="exceed"):
        provider.complete("Live.", USER, 140)
    provider.llm.create_completion.assert_not_called()


@pytest.mark.parametrize(("text", "stop"), [(RAW, "length"), ("garbage", "stop")])
def test_live_malformed_output_fails_closed(provider, text, stop):
    provider.llm.create_completion.return_value["choices"][0] = {
        "text": text,
        "finish_reason": stop,
    }
    with pytest.raises(RuntimeError, match="Incomplete"):
        provider.complete("Live.", USER, 140)


def sample(job):
    return {
        "id": job[0],
        "binding": job[2],
        "model": "structured",
        "runtime": "0.3.38",
        "threads": 8,
        "seconds": 0.5,
        "tokens": {"prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 21},
        "raw": RAW,
        "answer": TEXT,
        "status": "ok",
        "stop": "stop",
    }


def test_replay_checks_every_record_without_runtime(tmp_path):
    jobs = s.jobs(DATA)
    assert len(jobs) == 12
    path = tmp_path / "output.jsonl"
    rows = [sample(j) for j in jobs]
    export_jsonl(path, rows)
    assert list(s.checked(DATA, path)) == [j[0] for j in jobs]
    for bad in [rows[:-1], rows + [rows[-1]], rows[::-1]]:
        export_jsonl(path, bad)
        with pytest.raises(ValueError):
            s.checked(DATA, path)


@pytest.mark.parametrize(
    "change",
    [
        {"binding": "changed"},
        {"answer": "Text changed"},
        {"raw": "[]"},
        {"status": "invalid"},
        {"threads": 8.0},
        {"seconds": float("nan")},
        {"runtime": "unknown"},
        {"stop": "length"},
        {"tokens": {"prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 20}},
        {"tokens": {"prompt_tokens": 12, "completion_tokens": 257, "total_tokens": 269}},
        {"tokens": {"prompt_tokens": 12, "completion_tokens": True, "total_tokens": 13}},
    ],
)
def test_record_validation(change):
    job = ("case", "source", "original")
    with pytest.raises(ValueError):
        s.validate(sample(job) | change, job)


def test_resume_only_valid_prefix(tmp_path, monkeypatch):
    path = tmp_path / "out.jsonl"
    jobs = s.jobs(DATA)
    rows = [sample(j) for j in jobs]
    export_jsonl(path, rows[:-1])
    provider = Mock(runtime="0.3.38")
    provider.generate.return_value = {
        k: v for k, v in rows[-1].items() if k not in ("id", "model", "binding")
    }
    constructor = Mock(return_value=provider)
    monkeypatch.setattr(s, "StructuredQwen", constructor)
    s.run(DATA, tmp_path, path, 8)
    s.run(DATA, tmp_path, path, 8)
    assert s.read_records(path) == rows
    constructor.assert_called_once()
    provider.generate.assert_called_once_with(s.SYSTEM, jobs[-1][1], 256)
    export_jsonl(path, rows[1:3])
    with pytest.raises(ValueError, match="job"):
        s.run(DATA, tmp_path, path, 8)
    constructor.assert_called_once()
