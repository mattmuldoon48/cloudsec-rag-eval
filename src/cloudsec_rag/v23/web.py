"""Render the offline demo or serve a local, read-only hybrid search application."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from ..v2.semantic import embeddings
from .engine import Engine, score_runs
from .models import evaluate, records
from .transfer import transfer


def pilot(data):
    folder = data / "v23/generation"
    entries = records(data, None, folder)
    grades = evaluate(entries, folder)
    names = {"qwen": "Qwen3 0.6B", "qwen15": "Qwen2.5 1.5B", "qwen4": "Qwen3 4B"}
    models = [
        {
            "name": names[key],
            "passes": m["both_correct_supported"],
            "supported": m["both_supported"],
            "cited": m["both_correct_supported_and_cited"],
        }
        for key, m in grades["models"].items()
    ]
    cases = []
    for case, item, outputs in entries:
        notes = [f"[{i}] {n['title']} — {n['text']}" for i, n in enumerate(item["context"], 1)]
        answers = []
        for r in grades["results"]:
            if r["id"] != case.id:
                continue
            reviews = [
                f"{v['grade'].capitalize()} · {'Supported' if v['supported'] else 'Unsupported'} · {v['reason']}"
                for v in r["votes"]
            ]
            answers.append(
                {
                    "name": names[r["model"]],
                    "text": outputs[r["model"]]["answer"],
                    "passed": r["both_correct_supported"],
                    "reviews": reviews,
                }
            )
        cases.append(
            {
                "question": case.question,
                "reference": case.answer,
                "notes": notes,
                "answers": answers,
            }
        )
    return {"models": models, "cases": cases}


def group(metrics):
    return {
        "n": metrics["adaptive"]["count"],
        "rows": [
            {
                "label": "Adaptive" if k == "adaptive" else f"{k} notes",
                "complete": v["complete"],
                "words": v["mean_words"],
            }
            for k, v in metrics.items()
        ],
    }


def payload(data: Path, engine: Engine, mode: str):
    examples = json.loads((data / "v23/examples.json").read_text(encoding="utf-8"))
    vectors = embeddings(examples, cache=data / "v23/examples.npz")
    rank, selected, sentences = engine.rank(examples, vectors)
    runs = engine.batch(engine.tickets, engine.test_vectors, "original+v22")
    summary = score_runs(runs)
    extra, queries = transfer(data, engine)
    new_summary = score_runs(engine.batch(extra, queries, "transfer"))
    return {
        "mode": mode,
        "groups": [group(summary), group(new_summary)],
        "pilot": pilot(data),
        "notes": [vars(n) for n in engine.notes],
        "examples": [
            {
                "question": q,
                "results": {
                    k: engine.render(q, rank[i], selected[i], sentences[i], k)
                    for k in ["adaptive", "5", "10"]
                },
            }
            for i, q in enumerate(examples)
        ],
        "metrics": {
            "n": len(engine.tickets),
            "adaptive_complete": summary["adaptive"]["complete"],
            "fixed5_complete": summary["5"]["complete"],
            "fixed10_complete": summary["10"]["complete"],
            "adaptive_words": summary["adaptive"]["mean_words"],
            "words5": summary["5"]["mean_words"],
            "words10": summary["10"]["mean_words"],
        },
    }


def html(body):
    template = Path(__file__).with_name("app.html").read_text(encoding="utf-8")
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__APP_DATA__", raw)


def handler(engine, page):
    lock = Lock()

    class Request(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(12)

        def log_message(self, *args):
            # Never log query text or request paths.
            pass

        def send(self, status, obj):
            blob = page if obj is None else json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header(
                "Content-Type",
                ("text/html" if obj is None else "application/json") + "; charset=utf-8",
            )
            self.send_header("Content-Length", str(len(blob)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(blob)

        def allowed(self):
            host = self.headers.get("Host", "")
            return (
                host
                in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")
                and self.headers.get("Origin", "http://" + host) == "http://" + host
            )

        def do_GET(self):
            if not self.allowed():
                return self.send(403, {"error": "Use the local address."})
            if self.path == "/":
                return self.send(200, None)
            if self.path == "/health":
                return self.send(200, {"status": "ready", "notes": len(engine.notes)})
            self.send(404, {"error": "Unknown route."})

        def do_POST(self):
            if not self.allowed():
                return self.send(403, {"error": "Use the local address."})
            if self.path != "/api/search":
                return self.send(404, {"error": "Unknown route."})
            if self.headers.get_content_type() != "application/json":
                return self.send(415, {"error": "Expected JSON."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384 or "Transfer-Encoding" in self.headers:
                    return self.send(413, {"error": "Expected 1–16,384 bytes."})
                item = json.loads(self.rfile.read(size))
                if not isinstance(item, dict) or set(item) != {"question", "depth"}:
                    raise ValueError("Expected question and depth.")
                with lock:
                    answer = engine.search(item["question"], item["depth"])
            except (ValueError, RecursionError) as err:
                return self.send(400, {"error": str(err)[:180]})
            self.send(200, answer)

    return Request


def serve(data, model, port):
    engine = Engine(data, model)
    page = html(payload(data, engine, "server")).encode()
    with ThreadingHTTPServer(("127.0.0.1", port), handler(engine, page)) as server:
        print(f"CloudSecRAG ready at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
