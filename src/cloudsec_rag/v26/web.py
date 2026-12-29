"""Render paired studies alongside the V2.5 explorer and optional live search."""

from __future__ import annotations

import json
from http.server import ThreadingHTTPServer
from pathlib import Path

from ..v22.suite import check
from ..v23.engine import Engine
from ..v24.web import KEYWORDS
from ..v25.live import handler
from ..v25.web import payload as earlier_payload
from .study import evaluate


def payload(data, engine, mode, provider=None):
    base = earlier_payload(data, engine, mode, provider)
    report, (cases, local) = evaluate(data, engine, data / "v26/answers", data / "v26/reviews")
    same = report["depth"]["same_depth"]
    changes = len(report["depth"]["same_depth_changes"])
    base["v26"] = {
        "groups": [
            {
                "title": "Does adaptive retrieval beat ten notes?",
                "description": f"An AI assistant answered each question twice in separate sessions. The ranking stayed the same. Adaptive search chose 5, 8, 10 or 15 notes. Across all clouds, {changes} of {same} identical inputs changed pass status.",
                "labels": ["Fixed ten", "Adaptive"],
                "cases": cases,
            },
            {
                "title": "Does choosing a source first improve answers?",
                "description": "Qwen3.5 9B received the same five notes twice. The second run required a note number before each claim. The instructions and output limit also changed. Both runs received fresh reviews.",
                "labels": ["Original 9B", "Structured 9B"],
                "cases": local,
            },
        ]
    }
    return base


def html(body):
    check(
        body["mode"] == "server" or body.get("live") is None,
        "Static exports cannot enable generation",
    )
    template = Path(__file__).with_name("app.html").read_text(encoding="utf-8")
    check(
        template.count("__KEYWORD_SOURCE__") == template.count("__APP_DATA__") == 1,
        "App template changed",
    )
    keywords = KEYWORDS.read_text(encoding="utf-8").removeprefix("export ")
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__KEYWORD_SOURCE__", keywords).replace("__APP_DATA__", raw)


def serve(data, encoder, port, provider):
    engine = Engine(data, encoder)
    page = html(payload(data, engine, "server", provider)).encode()
    with ThreadingHTTPServer(("127.0.0.1", port), handler(engine, page, provider)) as server:
        print(f"CloudSecRAG ready at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
