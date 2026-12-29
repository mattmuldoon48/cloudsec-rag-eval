"""Read-only app combining saved model evaluations and live or offline note search."""

from __future__ import annotations

import json
from http.server import ThreadingHTTPServer
from pathlib import Path

from ..v22.suite import check, file_hash
from ..v23.engine import Engine
from ..v23.web import handler
from ..v23.web import payload as previous_payload
from .assessment import NAMES, analyze
from .examples import select_answers

KEYWORDS = Path(__file__).with_name("keywords.mjs")


def experiment(group, results, entries):
    paired = group == "paired"
    count = len(entries)
    complete = next(iter(results["models"].values()))["complete_context"]
    title = (
        "Does a more specific prompt help?" if paired else "How do the two local models compare?"
    )
    intro = (
        "Qwen3 4B answered the same 12 tickets with the original prompt and a revision asking for separate, cited decisions. Reviewers graded both versions together."
        if paired
        else "Two local models answered 12 different tickets using the revised prompt. Each received the same five notes for a given question."
    )
    description = (
        f"{intro} All required notes were present on {complete} of {count} tickets. "
        "The assistant used the same notes under a different inference budget. Its scores are exploratory."
    )
    models = [
        {
            "name": NAMES[k],
            "passes": m["both_correct_supported"],
            "supported": m["both_supported"],
            "cited": m["both_correct_supported_and_cited"],
            "formatted": m["formatted"],
        }
        for k, m in results["models"].items()
    ]
    table = {(r["id"], r["model"]): r for r in results["results"]}
    cases = []
    for c, item, outputs in entries:
        answers = []
        for k, r in outputs.items():
            grade = table[c.id, k]
            reasons = [
                f"{v['grade'].capitalize()} · {'Supported' if v['supported'] else 'Unsupported'} · {v['reason']}"
                for v in grade["votes"]
            ]
            answers.append(
                {
                    "name": NAMES[k],
                    "text": r["answer"],
                    "passed": grade["both_correct_supported"],
                    "formatted": grade["formatted"],
                    "reviews": reasons,
                }
            )
        notes = [f"[{i}] {n['title']} — {n['text']}" for i, n in enumerate(item["context"], 1)]
        cases.append(
            {"question": c.question, "reference": c.answer, "notes": notes, "answers": answers}
        )
    body = {"title": title, "description": description, "models": models, "cases": cases}
    if paired:
        stability = results["regrade"]
        body["stability"] = {
            "first": stability["earlier_passes"],
            "second": stability["new_passes"],
            "changed": [],
        }
        indices = {c.id: i for i, (c, _, _) in enumerate(entries)}
        for change in stability["changed"]:
            index = indices[change["id"]]
            body["stability"]["changed"].append(index)
            cases[index]["answers"][0]["earlier"] = {
                "passed": change["earlier_passed"],
                "reasons": [v["reason"] for v in change["earlier_votes"]],
            }
    return body


def browser_scores(data, engine):
    scores = json.loads((data / "v24/browser.json").read_text(encoding="utf-8"))
    check(
        scores["corpus"] == engine.corpus and file_hash(KEYWORDS) == scores["js_sha256"],
        "Rebuild browser benchmark",
    )
    groups = []
    for group in ("existing", "transfer"):
        m = scores["groups"][group]
        groups.append(
            {
                "n": m["adaptive"]["count"],
                "rows": [
                    {
                        "label": "Adaptive" if k == "adaptive" else f"{k} notes",
                        "words": m[k]["mean_words"],
                        "complete": m[k]["complete"],
                    }
                    for k in ("adaptive", "5", "10")
                ],
            }
        )
    return groups


def payload(data, engine, mode):
    check(mode in ("offline", "server"), "Expected server or offline mode")
    base = previous_payload(data, engine, mode)
    source = data / "v24/generated"
    votes = data / "v24/votes"
    report, _, entries = analyze(data, source, votes, engine)
    base["experiment"] = {"groups": [experiment(k, res, entries[k]) for k, res in report.items()]}
    base["browser"] = browser_scores(data, engine)
    for example, reply in zip(base["examples"], select_answers(data, source, votes), strict=True):
        check(
            reply["question"] == example["question"]
            and reply["ranked"] == example["results"]["5"]["ranked"],
            "Mismatched saved example",
        )
        example["answer"] = {k: reply[k] for k in ("text", "ranked", "model", "visible", "reason")}
    return base


def html(body):
    template = Path(__file__).with_name("app.html").read_text(encoding="utf-8")
    keywords = KEYWORDS.read_text(encoding="utf-8").removeprefix("export ")
    check(
        template.count("__APP_DATA__") == template.count("__KEYWORD_SOURCE__") == 1,
        "App template changed",
    )
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__KEYWORD_SOURCE__", keywords).replace("__APP_DATA__", raw)


def serve(data, model, port):
    engine = Engine(data, model)
    page = html(payload(data, engine, "server")).encode()
    with ThreadingHTTPServer(("127.0.0.1", port), handler(engine, page)) as server:
        print(f"CloudSecRAG ready at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
