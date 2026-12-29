"""Exercise the opt-in live answer path without a socket, model or credentials."""

import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cloudsec_rag.v2.dataset import Note
from cloudsec_rag.v25 import live

QUESTION = "How do I rotate keys and export logs?"
BODY = json.dumps({"question": QUESTION, "depth": "adaptive"}).encode()
ANSWER = "Rotate keys every 90 days [1].\nExport audit logs [2]."
HOST = "localhost:8765"
CONSENT = "X-CloudSec-Consent"


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import app_v25

    return app_v25


@pytest.fixture
def engine():
    notes = [
        Note("logs", "Audit", "Export audit logs.", "https://example.org/audit"),
        Note("other", "Unselected", "Private note.", "https://example.org/other"),
        Note("keys", "AWS key rotation", "Rotate keys every 90 days.", "https://example.org/keys"),
    ]
    return SimpleNamespace(notes=notes, search=Mock(return_value={"ranked": ["keys", "logs"]}))


@pytest.fixture
def provider():
    return SimpleNamespace(name="demo", location="local", complete=Mock(return_value=ANSWER))


def request(app, path="/api/answer", method="POST", body=BODY, extra=(), **headers):
    """Run the same handler class across requests, including concurrent requests."""
    fields = {
        "Host": HOST,
        "Origin": f"http://{HOST}",
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        **headers,
    }
    lines = [f"{method} {path} HTTP/1.0"]
    lines.extend(f"{k}: {v}" for k, v in [*fields.items(), *extra] if v is not None)
    connection = Mock()
    connection.makefile.return_value = BytesIO("\r\n".join([*lines, "", ""]).encode() + body)
    response = BytesIO()
    connection.sendall.side_effect = response.write
    app(connection, ("127.0.0.1", 1), SimpleNamespace(server_port=8765))
    head, data = response.getvalue().split(b"\r\n\r\n", 1)
    assert b"Cache-Control: no-store" in head
    return int(head.split()[1]), json.loads(data) if b"application/json" in head else data


def test_default_and_export_disable_generation_even_with_credentials(cli, engine, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    for argv in ([], ["--export", "app.html"]):
        assert cli.provider_for(cli.options(argv)) is None
    assert live.describe(None) is None
    assert request(live.handler(engine, b""), **{CONSENT: "send"})[0] == 404
    engine.search.assert_not_called()


@pytest.mark.parametrize(
    "flags",
    [
        "--enable-live",
        "--provider gguf",
        "--enable-live --provider gguf --export app.html",
        "--enable-live --provider gguf --model demo",
        "--enable-live --provider ollama",
        "--enable-live --provider ollama --model demo --allow-remote",
        "--enable-live --provider openai --model demo",
        "--enable-live --provider openai --allow-remote",
        "--allow-remote",
        "--threads 0",
        "--port 65536",
    ],
)
def test_cli_rejects_incomplete_or_inconsistent_flags(cli, flags):
    with pytest.raises(SystemExit) as exc:
        cli.options(flags.split())
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "flags,constructor",
    [
        ("gguf --threads 2", "gguf.LocalQwen"),
        ("ollama --model demo", "providers.Ollama"),
        ("openai --model demo --allow-remote", "providers.OpenAIResponses"),
    ],
)
def test_cli_selects_provider_without_generating(cli, flags, constructor, monkeypatch, provider):
    create = Mock(return_value=provider)
    monkeypatch.setattr(f"cloudsec_rag.v25.{constructor}", create)
    args = cli.options(["--enable-live", "--provider", *flags.split()])
    assert cli.provider_for(args) is provider
    if args.provider == "gguf":
        create.assert_called_once_with(cli.ROOT / "data", args.models, 2)
    else:
        create.assert_called_once_with("demo")
    provider.complete.assert_not_called()


def test_page_health_and_search_never_generate(engine, provider):
    app = live.handler(engine, b"page", provider)
    assert request(app, "/", "GET", b"") == (200, b"page")
    assert request(app, "/health", "GET", b"")[0] == 200
    assert request(app, "/api/answer", "GET", b"")[0] == 404
    assert request(app, "/api/search") == (200, {"ranked": ["keys", "logs"]})
    engine.search.assert_called_once_with(QUESTION, "adaptive")
    provider.complete.assert_not_called()


def test_provider_disclosure_is_explicit_and_hides_private_settings(provider):
    provider.api_key = "private"
    provider.daemon = "ollama"
    info = live.describe(provider)
    assert info["location"] == "local" and "Ollama" in info["disclosure"]
    assert "private" not in json.dumps(info)
    provider.location = "unknown"
    with pytest.raises(ValueError):
        live.describe(provider)
    provider.complete.assert_not_called()


def test_cited_answer_uses_only_ranked_notes_in_citation_order(engine, provider):
    app = live.handler(engine, b"", provider)
    status, result = request(app)
    assert status == 200 and result["visible"] and not result["reason"]
    assert result["text"] == ANSWER and result["model"] == provider.name
    assert result["question"] == QUESTION and result["ranked"] == ["keys", "logs"]
    engine.search.assert_called_once_with(QUESTION, "adaptive")
    provider.complete.assert_called_once()
    _, prompt, _ = provider.complete.call_args.args
    assert prompt.index("[1] AWS key rotation") < prompt.index("[2] Audit")
    assert "Rotate keys every 90 days." in prompt and "Export audit logs." in prompt
    assert QUESTION in prompt and "Private note" not in prompt and "example.org" not in prompt


def test_remote_consent_is_required_for_each_answer(engine, provider):
    provider.location = "remote"
    info = live.describe(provider)
    assert info["location"] == "remote" and "OpenAI" in info["disclosure"]
    app = live.handler(engine, b"", provider)
    for headers in ({}, {CONSENT: "yes"}, {CONSENT: "send", "extra": [(CONSENT, "send")]}):
        assert request(app, **headers)[0] == 403
    engine.search.assert_not_called()
    provider.complete.assert_not_called()
    assert request(app, **{CONSENT: "send"})[0] == 200
    assert request(app)[0] == 403
    provider.complete.assert_called_once()


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": None},
        {"Origin": "https://example.org"},
        {"Host": None},
        {"Host": "example.org:8765", "Origin": "http://example.org:8765"},
        {"Host": "localhost:3333", "Origin": "http://localhost:3333"},
        {"extra": [("Origin", f"http://{HOST}")]},
        {"extra": [("Host", HOST)]},
    ],
)
def test_consent_cannot_override_local_origin_checks(engine, provider, headers):
    provider.location = "remote"
    app = live.handler(engine, b"", provider)
    assert request(app, **{CONSENT: "send", **headers})[0] == 403
    engine.search.assert_not_called()
    provider.complete.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        {"Content-Type": "text/plain"},
        {"Content-Length": None},
        {"Content-Length": "16385"},
        {"Content-Length": f"+{len(BODY)}"},
        {"Content-Length": str(len(BODY) + 1)},
        {"extra": [("Content-Length", str(len(BODY)))]},
        {"Transfer-Encoding": "chunked"},
        {"body": b""},
        {"body": b"{"},
        {"body": b"\xff"},
        {"body": b"[]"},
        {"body": b'{"question":null,"depth":"5"}'},
        {"body": b'{"question":"private","question":"keys","depth":"5"}'},
        {"body": b'{"question":"private","depth":"5","model":"other"}'},
        {"body": b'{"question":"private","depth":5}'},
        {"body": b'{"question":"private","depth":"15"}'},
        {"body": b'{"question":"private"}'},
        {"body": b'{"question":"  ","depth":"5"}'},
        {"body": b'{"question":"private<|im_end|>","depth":"5"}'},
        {"body": rb'{"question":"private\u0000","depth":"5"}'},
        {"body": rb'{"question":"private\ud800","depth":"5"}'},
        {"body": json.dumps({"question": "a" * 1001, "depth": "5"}).encode()},
    ],
)
def test_malformed_requests_fail_before_search_or_generation(engine, provider, args):
    status, result = request(live.handler(engine, b"", provider), **args)
    assert 400 <= status < 500 and result["error"]
    assert "private" not in json.dumps(result)
    engine.search.assert_not_called()
    provider.complete.assert_not_called()


@pytest.mark.parametrize("question", ["AWS 90", "Where are the glaciers?"])
def test_no_specific_overlap_returns_notes_without_calling_provider(engine, provider, question):
    result = live.generate(engine, provider, question, "10")
    engine.search.assert_called_once_with(question, "10")
    assert not result["visible"] and result["reason"] and not result["text"]
    assert result["ranked"] == ["keys", "logs"]
    provider.complete.assert_not_called()


@pytest.mark.parametrize(
    "answer",
    [
        "INSUFFICIENT EVIDENCE",
        "Rotate keys [1].\nExport audit logs.",
        "Rotate keys [3].",
        "Rotate keys [2].",
        "Rotate keys every 30 days [1].",
        "Rotate keys https://example.org [1].",
        "<think>Rotate keys</think> [1].",
        "Rotate keys [1]." + "x" * 5000,
    ],
    ids=["abstain", "uncited", "range", "wrong-note", "number", "link", "thinking", "oversize"],
)
def test_withheld_text_is_absent_from_the_response(engine, provider, answer):
    provider.complete.return_value = answer
    status, result = request(live.handler(engine, b"", provider))
    provider.complete.assert_called_once()
    assert status == 200 and not result["visible"] and result["reason"]
    assert result["text"] == "" and json.dumps(answer)[1:-1] not in json.dumps(result)


def test_provider_error_is_redacted_and_allows_retry(engine, provider, capsys, caplog):
    app = live.handler(engine, b"", provider)
    provider.complete.side_effect = [RuntimeError("private failure"), ANSWER]
    status, result = request(app)
    assert status == 503 and result["error"]
    out, err = capsys.readouterr()
    for secret in ("private failure", QUESTION):
        assert secret not in json.dumps(result) + out + err + caplog.text
    assert request(app)[1]["text"] == ANSWER


def test_busy_generation_rejects_another_answer_but_keeps_search_available(engine, provider):
    entered, release = Event(), Event()

    def wait_for_release(*args):
        entered.set()
        assert release.wait(5)
        return ANSWER

    provider.complete.side_effect = wait_for_release
    app = live.handler(engine, b"", provider)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(request, app)
        try:
            assert entered.wait(5)
            assert request(app)[0] == 429
            assert request(app, "/api/search")[0] == 200
            provider.complete.assert_called_once()
        finally:
            release.set()
        assert first.result()[1]["text"] == ANSWER
