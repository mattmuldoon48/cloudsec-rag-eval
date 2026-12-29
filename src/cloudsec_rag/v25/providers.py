"""Explicit live generation adapters. No credentials or HTTP traffic at import time."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable

import httpx

from ..v2.dataset import _unique_object

_BODY_LIMIT = 512 * 1024
_TEXT_LIMIT = 16 * 1024
_TIMEOUT = httpx.Timeout(120.0, connect=10.0, write=15.0, pool=10.0)


def _model(value: str) -> str:
    # This ID is also a UI label. Reject URLs, paths, accidental keys and control characters.
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", value)
        or value.lower().startswith("sk-")
    ):
        raise RuntimeError("Supply a valid model ID.")
    return value


def _validate(system: str, user: str, max_tokens: int) -> None:
    if not all(isinstance(s, str) and s.strip() for s in (system, user)):
        raise RuntimeError("Supply nonempty instructions and a question.")
    if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
        raise RuntimeError("The output token limit must be between 1 and 4096.")


def _check_headers(response: httpx.Response) -> None:
    # Reject error bodies before the SDK can buffer or interpret them.
    if (
        response.status_code != 200
        or response.headers.get("content-type", "").split(";")[0].strip().lower()
        != "application/json"
        or response.headers.get("content-encoding", "identity").lower() != "identity"
        or not 0 <= int(response.headers.get("content-length", "0")) <= _BODY_LIMIT
    ):
        response.close()
        raise ValueError("Unexpected HTTP response")


def _client() -> httpx.Client:
    return httpx.Client(
        timeout=_TIMEOUT,
        trust_env=False,
        follow_redirects=False,
        headers={"Accept-Encoding": "identity"},
        event_hooks={"response": [_check_headers]},
    )


def _read(chunks: Iterable[bytes]) -> dict:
    body = bytearray()
    for chunk in chunks:
        if len(body) + len(chunk) > _BODY_LIMIT:
            raise ValueError("Oversized body")
        body.extend(chunk)
    data = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(data, dict) or data.get("error") is not None:
        raise ValueError("Invalid response")
    return data


def _text(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.encode("utf-8")) > _TEXT_LIMIT:
        raise ValueError("Missing or oversized answer")
    return value.strip()


class Ollama:
    """Call only the loopback daemon. Configure the daemon itself for local-only use."""

    location = "local"
    daemon = "ollama"

    def __init__(self, model: str):
        self.name = _model(model)
        if self.name.lower().endswith(("-cloud", ":cloud")):
            raise RuntimeError("Choose a locally installed Ollama model.")

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        _validate(system, user, max_tokens)
        payload = {
            "model": self.name,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "think": False,
            "options": {"num_predict": max_tokens, "temperature": 0},
        }
        try:
            with (
                _client() as client,
                client.stream("POST", "http://127.0.0.1:11434/api/chat", json=payload) as response,
            ):
                data = _read(response.iter_bytes())
            message = data["message"]
            if (
                data.get("done") is not True
                or data.get("done_reason") != "stop"
                or message.get("role") != "assistant"
                or message.get("tool_calls")
            ):
                raise ValueError("Expected a completed text response")
            return _text(message["content"])
        except Exception:  # noqa: BLE001 - the public boundary must redact arbitrary provider errors.
            # Never echo provider exceptions, which may contain prompts or request details.
            raise RuntimeError("Ollama did not return a complete, usable answer.") from None


class OpenAIResponses:
    """Use only the official Responses endpoint, with provider-side response storage disabled."""

    location = "remote"

    def __init__(self, model: str):
        self.name = _model(model)

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        _validate(system, user, max_tokens)
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Set OPENAI_API_KEY in the server environment.")
        try:
            from openai import OpenAI

            with _client() as http:
                client = OpenAI(
                    api_key=key,
                    base_url="https://api.openai.com/v1",
                    http_client=http,
                    timeout=_TIMEOUT,
                    max_retries=0,
                )
                # Read a single non-SSE JSON response incrementally to enforce the byte cap.
                with client.responses.with_streaming_response.create(
                    model=self.name,
                    instructions=system,
                    input=user,
                    max_output_tokens=max_tokens,
                    store=False,
                    stream=False,
                ) as response:
                    data = _read(response.iter_bytes())
            if data.get("status") != "completed" or data.get("incomplete_details") is not None:
                raise ValueError("Incomplete response")
            parts = []
            for item in data["output"]:
                if item["type"] == "reasoning":
                    continue
                if (
                    item["type"] != "message"
                    or item["role"] != "assistant"
                    or item["status"] != "completed"
                    or not item["content"]
                ):
                    raise ValueError("Unexpected output type")
                for part in item["content"]:
                    if part["type"] != "output_text" or not isinstance(part["text"], str):
                        raise ValueError("Expected text")
                    parts.append(part["text"])
            return _text("".join(parts))
        except Exception:  # noqa: BLE001 - the public boundary must redact arbitrary provider errors.
            raise RuntimeError("OpenAI did not return a complete, usable answer.") from None
