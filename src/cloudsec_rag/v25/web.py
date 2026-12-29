"""V2.5 app and public static export. Model calls exist only in the loopback service."""

from __future__ import annotations

import json
from http.server import ThreadingHTTPServer
from pathlib import Path

from ..v22.suite import check
from ..v23.engine import Engine
from ..v24.web import KEYWORDS
from ..v24.web import payload as earlier_payload
from .live import describe, handler
from .study import LABELS, evaluate


def group_view(name, summary, groups):
    local = name == "local"
    title = (
        "How did the larger local model perform?"
        if local
        else "Did extra evidence improve answers?"
    )
    metrics = list(summary["models"].values())
    description = (
        "Both local models received the same five notes and instructions on 12 selected questions. Model family, size and chat template changed. The sample is too small to establish a winner."
        if local
        else f"On 24 other questions, the assistant used {metrics[0]['mean_words']:.0f} words of evidence on average with five notes and {metrics[1]['mean_words']:.0f} at adaptive depth. Independent runs on {summary['same_depth']} identical inputs had {len(summary['same_depth_changes'])} changes in pass status. Reviewers could see the note count. These results apply to the assistant only."
    )
    models = [
        {
            "name": LABELS[k],
            "passes": m["passed"],
            "formatted": m["formatted"],
            "supported": m["supported"],
            "cited": m["cited"],
        }
        for k, m in summary["models"].items()
    ]
    rows = {(r["id"], r["model"]): r for r in summary["rows"]}
    left, right = (
        (groups["local"], groups["local"]) if local else (groups["fixed"], groups["adaptive"])
    )
    cases = []
    for (c, short, original), (other, long, second) in zip(left, right, strict=True):
        check(
            c == other and short["context"] == long["context"][: len(short["context"])],
            "Misaligned study inputs",
        )
        choices = []
        for model, record in (original | second).items():
            row = rows[c.id, model]
            reviews = [
                f"{v['grade'].capitalize()} · {'Supported' if v['supported'] else 'Unsupported'} · {v['reason']}"
                for v in row["votes"]
            ]
            choices.append(
                {
                    "name": LABELS[model],
                    "text": record["answer"],
                    "depth": row["depth"],
                    "passed": row["passed"],
                    "formatted": row["formatted"],
                    "reviews": reviews,
                }
            )
        notes = [f"[{i}] {n['title']} — {n['text']}" for i, n in enumerate(long["context"], 1)]
        cases.append(
            {"question": c.question, "notes": notes, "reference": c.answer, "answers": choices}
        )
    view = {"title": title, "description": description, "models": models, "cases": cases}
    if local:
        review = summary["regrade"]
        positions = {c.id: i for i, (c, _, _) in enumerate(left)}
        changed = []
        for row in review["changed"]:
            index = positions[row["id"]]
            changed.append(index)
            cases[index]["answers"][0]["earlier"] = {
                "passed": row["earlier_passed"],
                "reasons": [v["reason"] for v in row["earlier_votes"]],
            }
        view["stability"] = {
            "first": review["earlier_passes"],
            "second": review["new_passes"],
            "changed": changed,
        }
    return view


def payload(data, engine, mode, provider=None):
    check(mode == "server" or provider is None, "Static exports cannot enable a provider")
    base = earlier_payload(data, engine, mode)
    base["live"] = describe(provider)
    report, groups = evaluate(data, engine, data / "v25/records", data / "v25/votes")
    base["study"] = {"groups": [group_view(k, s, groups) for k, s in report.items()]}
    return base


def html(body):
    check(
        body["mode"] == "server" or body.get("live") is None,
        "Static exports cannot enable generation",
    )
    template = Path(__file__).with_name("app.html").read_text(encoding="utf-8")
    keywords = KEYWORDS.read_text(encoding="utf-8").removeprefix("export ")
    check(
        template.count("__KEYWORD_SOURCE__") == template.count("__APP_DATA__") == 1,
        "App template changed",
    )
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
