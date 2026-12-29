"""Exercise both clients through the real HTTPX request path with a fake transport."""

import json
from unittest.mock import Mock

import httpx
import pytest

from cloudsec_rag.v25.providers import Ollama, OpenAIResponses


def ollama_json():
    return {
        "done": True,
        "done_reason": "stop",
        "message": {"role": "assistant", "content": "  Result [1].\n", "thinking": "ignored"},
    }


def openai_json():
    return {
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": []},
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": "Result "},
                    {"type": "output_text", "text": "[1]."},
                ],
            },
        ],
    }


@pytest.fixture()
def transport(monkeypatch):
    # No actual network, key or API client substitution. The real installed SDK serializes the request.
    mock = Mock()

    def send(self, request):
        request.read()
        return mock(request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    monkeypatch.setenv("OPENAI_API_KEY", "test-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unexpected.invalid/v1")
    monkeypatch.setenv("OLLAMA_HOST", "https://unexpected.invalid")
    monkeypatch.setenv("HTTPS_PROXY", "http://unexpected.invalid")
    return mock


def test_local_request(transport):
    client = Ollama("qwen3.5:9b")
    assert client.location == "local"
    transport.assert_not_called()
    transport.return_value = httpx.Response(200, json=ollama_json())
    assert client.complete("rules", "question", 128) == "Result [1]."
    transport.assert_called_once()
    req = transport.call_args.args[0]
    assert str(req.url) == "http://127.0.0.1:11434/api/chat"
    assert req.headers["accept-encoding"] == "identity"
    assert req.method == "POST" and "authorization" not in req.headers
    assert json.loads(req.content) == {
        "model": "qwen3.5:9b",
        "messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "question"},
        ],
        "stream": False,
        "think": False,
        "options": {"num_predict": 128, "temperature": 0},
    }
    assert all(0 < n <= 120 for n in req.extensions["timeout"].values())


def test_remote_request(transport):
    client = OpenAIResponses("test-model")
    assert client.location == "remote"
    transport.assert_not_called()
    transport.return_value = httpx.Response(200, json=openai_json())
    assert client.complete("rules", "question", 256) == "Result [1]."
    transport.assert_called_once()
    req = transport.call_args.args[0]
    assert str(req.url) == "https://api.openai.com/v1/responses"
    assert req.headers["accept-encoding"] == "identity"
    assert req.method == "POST" and req.headers["authorization"] == "Bearer test-value"
    assert json.loads(req.content) == {
        "model": "test-model",
        "instructions": "rules",
        "input": "question",
        "max_output_tokens": 256,
        "store": False,
        "stream": False,
    }
    assert all(0 < n <= 120 for n in req.extensions["timeout"].values())


def test_missing_key(transport, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIResponses("test").complete("rules", "question", 100)
    transport.assert_not_called()


@pytest.mark.parametrize(
    "model", ["", "   ", "a\nb", "https://example.com", "sk-secret", "test:cloud", "foo:32b-cloud"]
)
def test_invalid_ollama_id(model):
    with pytest.raises(RuntimeError):
        Ollama(model)


@pytest.mark.parametrize(
    "bad",
    [
        {"done": False},
        {"done_reason": "length"},
        {"error": "test-value"},
        {"done": 1},
        {"message": None},
        {"message": {"role": "user", "content": "secret"}},
        {"message": {"role": "assistant", "content": False}},
        {"message": {"role": "assistant", "content": "  "}},
        {"message": {"role": "assistant", "content": "x" * 17000}},
        {"message": {"role": "assistant", "content": "OK", "tool_calls": [{}]}},
    ],
)
def test_reject_ollama_response(transport, bad):
    transport.return_value = httpx.Response(200, json=ollama_json() | bad)
    with pytest.raises(RuntimeError, match="^Ollama did not return a complete, usable answer.$"):
        Ollama("test").complete("rules", "question", 128)
    transport.assert_called_once()


@pytest.mark.parametrize(
    "bad",
    [
        {"status": "incomplete"},
        {"incomplete_details": {"reason": "max_output_tokens"}},
        {"error": "test-value"},
        {"output": []},
        {"output": None},
        {"output": [{"type": "reasoning"}]},
        {"output": [{"type": "function_call"}]},
    ],
)
def test_reject_openai_response(transport, bad):
    transport.return_value = httpx.Response(200, json=openai_json() | bad)
    with pytest.raises(RuntimeError, match="^OpenAI did not return a complete, usable answer.$"):
        OpenAIResponses("test").complete("rules", "question", 128)
    transport.assert_called_once()


@pytest.mark.parametrize(
    "bad",
    [
        {"status": "incomplete"},
        {"content": []},
        {"role": "user"},
        {"content": [{"type": "refusal", "refusal": "decline"}]},
        {"content": [{"type": "output_text", "text": 123}]},
        {"content": [{"type": "output_text", "text": " "}]},
        {"content": [{"type": "output_text", "text": "x" * 17000}]},
    ],
)
def test_reject_openai_message(transport, bad):
    data = openai_json()
    data["output"][1].update(bad)
    transport.return_value = httpx.Response(200, json=data)
    with pytest.raises(RuntimeError, match="^OpenAI did not return a complete, usable answer.$"):
        OpenAIResponses("test").complete("rules", "question", 128)
    transport.assert_called_once()


@pytest.mark.parametrize("provider", [Ollama, OpenAIResponses])
@pytest.mark.parametrize("tokens", [True, -1, 0, 4097, "512"])
def test_invalid_budget(transport, provider, tokens):
    with pytest.raises(RuntimeError):
        provider("test").complete("rules", "question", tokens)
    transport.assert_not_called()


@pytest.mark.parametrize("provider", [Ollama, OpenAIResponses])
@pytest.mark.parametrize(
    "failure",
    ["timeout", "redirect", "server", "ratelimit", "json", "content-type", "size", "stream"],
)
def test_http_boundary_is_bounded_and_errors_are_redacted(transport, provider, failure):
    secret = "sensitive-input-test-value"
    if failure == "timeout":
        transport.side_effect = httpx.ReadTimeout(secret)
    elif failure == "redirect":
        transport.return_value = httpx.Response(
            307, headers={"Location": "https://example.invalid/secret"}
        )
    elif failure in {"server", "ratelimit"}:
        transport.return_value = httpx.Response(
            503 if failure == "server" else 429, json={"error": secret}
        )
    elif failure == "stream":
        # A valid JSON object larger than the cap without a Content-Length header.
        data = ollama_json() if provider is Ollama else openai_json()
        wire = json.dumps(data | {"ignored": "a" * 540000}).encode()
        transport.return_value = httpx.Response(
            200, headers={"Content-Type": "application/json"}, stream=httpx.ByteStream(wire)
        )
    else:
        headers = {"Content-Type": "text/html" if failure == "content-type" else "application/json"}
        if failure == "size":
            headers["Content-Length"] = "900000"
        data = ollama_json() if provider is Ollama else openai_json()
        wire = b"wrong JSON" if failure == "json" else json.dumps(data).encode()
        transport.return_value = httpx.Response(200, headers=headers, content=wire)
    with pytest.raises(RuntimeError) as err:
        provider("test").complete("rules", secret, 128)
    assert "test-value" not in str(err.value)
    assert "did not return a complete, usable answer" in str(err.value)
    transport.assert_called_once()
