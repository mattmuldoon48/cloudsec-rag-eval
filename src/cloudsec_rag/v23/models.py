"""Fixed-context generation and blinded grading on the V2.3 comparison sample."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from statistics import median

from ..v22.assessment import GRADES, citation_stats, read_jsonl
from ..v22.generate import prompt as prompt22
from ..v22.suite import check, digest, export_jsonl, file_hash, verified_packets


def protocol(data):
    return json.loads((data / "v23/protocol.json").read_text(encoding="utf-8"))["generation"]


def model_input(item):
    # Both instruction-only checkpoints use ChatML without a reasoning prefix.
    return prompt22("qwen", item).removesuffix("<think>\n\n</think>\n\n")


def sample(data: Path, v22: Path | None):
    config = protocol(data)
    if v22 is not None and (v22 / "retrieval.json").exists():
        entries, _ = verified_packets(data, v22)
    else:
        entries = read_jsonl(data / "v23/generation/packets.jsonl")
    selected = [p for p in entries if p["id"] in config["ids"]]
    check(
        [p["id"] for p in selected] == config["ids"]
        and digest(selected) == config["packets_sha256"],
        "Changed model inputs",
    )
    check(file_hash(data / "v22/rubric.md") == config["rubric_sha256"], "Review rubric changed")
    return selected


def bind(cfg, name, item):
    return digest([cfg, name, item, model_input(item)])


def verify(path, spec):
    check(
        path.stat().st_size == spec["size"] and file_hash(path) == spec["sha256"],
        "Incorrect checkpoint, see data/v23/protocol.json",
    )


def run(data, v22, out, folder, name, threads):
    import llama_cpp

    cfg = protocol(data)
    entries = sample(data, v22)
    model = folder / f"{name}.gguf"
    verify(model, cfg["models"][name])
    check(1 <= threads <= 128, "Invalid thread count")
    llm = llama_cpp.Llama(
        model_path=str(model),
        n_ctx=2048,
        n_batch=512,
        n_threads=threads,
        n_threads_batch=threads,
        seed=cfg["seed"],
        n_gpu_layers=0,
        verbose=False,
    )
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.jsonl"
    previous = read_jsonl(path) if path.exists() else []
    check(len(previous) <= len(entries), "Unexpected generation rows")
    with path.open("a", encoding="utf-8") as sink:
        for i, item in enumerate(entries):
            signature = bind(cfg, name, item)
            if i < len(previous):
                row = previous[i]
                check(
                    row["binding"] == signature
                    and row["runtime"] == llama_cpp.__version__
                    and row["threads"] == threads
                    and row["id"] == item["id"]
                    and row["model"] == name,
                    "Incompatible partial run",
                )
                continue
            text = model_input(item)
            check(
                len(llm.tokenize(text.encode(), add_bos=False, special=True)) + cfg["max_tokens"]
                <= 2048,
                "Too many input tokens",
            )
            llm.reset()
            start = time.perf_counter()
            res = llm.create_completion(
                prompt=text,
                temperature=cfg["temperature"],
                max_tokens=cfg["max_tokens"],
                repeat_penalty=1.0,
                seed=cfg["seed"],
                stop=["<|im_end|>", "<|im_start|>"],
            )
            dt = time.perf_counter() - start
            choice = res["choices"][0]
            row = {
                "model": name,
                "id": item["id"],
                "runtime": llama_cpp.__version__,
                "threads": threads,
                "binding": signature,
                "answer": choice["text"].strip(),
                "tokens": res["usage"],
                "stop": choice["finish_reason"],
                "seconds": round(dt, 4),
            }
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            print(f"{name} {i + 1}/{len(entries)} {item['id']} {dt:.2f}s", flush=True)


def records(data, v22, folder):
    from ..v22.generate import binding as old_binding
    from ..v22.suite import load

    cfg = protocol(data)
    inputs = sample(data, v22)
    settings = json.loads((data / "v22/protocol.json").read_text(encoding="utf-8"))["generation"]
    cases = {c.id: c for c in load(data)[1].cases}
    entries = {
        "qwen": [
            r
            for r in read_jsonl(data / "v22/reviews/responses.jsonl")
            if r["model"] == "qwen" and r["id"] in cfg["ids"]
        ]
    }
    for name in cfg["models"]:
        entries[name] = read_jsonl(folder / f"{name}.jsonl")
    result = []
    for name, rows in entries.items():
        check([r["id"] for r in rows] == cfg["ids"], "Missing or unordered generation records")
    for i, item in enumerate(inputs):
        case = cases[item["id"]]
        check(item["question"] == case.question, "Stale question")
        answers = {}
        for name, rows in entries.items():
            row = rows[i]
            expected = (
                old_binding(name, item, settings) if name == "qwen" else bind(cfg, name, item)
            )
            check(row["model"] == name and row["binding"] == expected, "Stale generation records")
            check(
                isinstance(row["answer"], str)
                and row["seconds"] > 0
                and row["stop"] in {"length", "stop"}
                and 0 <= row["tokens"]["completion_tokens"] <= cfg["max_tokens"],
                "Invalid generation metadata",
            )
            answers[name] = row
        result.append((case, item, answers))
    return result


def blinded(entries, reviewer):
    import random

    rng = random.Random("v2.3-" + reviewer)
    keys = {}
    jobs = []
    for case, item, answers in entries:
        choices = []
        for name, row in answers.items():
            tag = digest([reviewer, vars(case), item, row])[:12]
            check(tag not in keys, "Repeated review key")
            keys[tag] = (case.id, name)
            choices.append({"tag": tag, "text": row["answer"]})
        rng.shuffle(choices)
        jobs.append(
            {
                "question": case.question,
                "reference": case.answer,
                "notes": [
                    f"[{j}] {n['title']} — {n['text']}" for j, n in enumerate(item["context"], 1)
                ],
                "answers": choices,
            }
        )
    rng.shuffle(jobs)
    return jobs, keys


def export_jobs(data, entries, folder):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "rubric.md").write_bytes((data / "v22/rubric.md").read_bytes())
    for reviewer in "ab":
        export_jsonl(folder / f"{reviewer}.jsonl", blinded(entries, reviewer)[0])


def read_votes(entries, folder, reviewer):
    _, keys = blinded(entries, reviewer)
    votes = read_jsonl(folder / f"votes{reviewer}.jsonl")
    result = {}
    for vote in votes:
        check(
            isinstance(vote, dict) and set(vote) == {"tag", "grade", "supported", "reason"},
            "Malformed review",
        )
        tag = vote["tag"]
        check(
            isinstance(tag, str) and tag in keys and keys[tag] not in result,
            "Unknown, stale or duplicate review",
        )
        check(
            vote["grade"] in GRADES
            and type(vote["supported"]) is bool
            and isinstance(vote["reason"], str)
            and vote["reason"].strip(),
            "Invalid vote",
        )
        result[keys[tag]] = vote
    check(len(result) == len(keys), "Missing review")
    return result


def evaluate(entries, folder):
    votes = [read_votes(entries, folder, r) for r in "ab"]
    rows = []
    for case, item, answers in entries:
        top = [n["id"] for n in item["context"]]
        row = {"evidence": case.evidence, "rankings": {"hybrid": top}}
        for name, result in answers.items():
            pair = [v[case.id, name] for v in votes]
            stats = citation_stats(row, result["answer"])
            rows.append(
                {
                    "id": case.id,
                    "model": name,
                    "votes": pair,
                    "citations": stats,
                    "complete_context": set(case.evidence) <= set(top),
                    "both_correct_supported": all(
                        v["grade"] == "correct" and v["supported"] for v in pair
                    ),
                    "both_supported": all(v["supported"] for v in pair),
                    "capped": result["stop"] == "length",
                    "seconds": result["seconds"],
                }
            )
    by_model = {}
    for name in entries[0][2]:
        subset = [r for r in rows if r["model"] == name]
        totals = {
            f: sum(r[f] for r in subset)
            for f in ("both_correct_supported", "both_supported", "complete_context", "capped")
        }
        by_model[name] = {
            "count": len(subset),
            **totals,
            "both_correct_supported_and_cited": sum(
                r["both_correct_supported"]
                and r["citations"]["covers"]
                and not r["citations"]["invalid"]
                for r in subset
            ),
            "cites_all_required": sum(r["citations"]["covers"] for r in subset),
            "out_of_range": sum(bool(r["citations"]["invalid"]) for r in subset),
            "grades": [dict(Counter(r["votes"][i]["grade"] for r in subset)) for i in range(2)],
            "median_run_seconds": round(median(r["seconds"] for r in subset), 3),
        }
    return {
        "models": by_model,
        "answers": len(rows),
        "grade_agreement": sum(r["votes"][0]["grade"] == r["votes"][1]["grade"] for r in rows),
        "support_agreement": sum(
            r["votes"][0]["supported"] == r["votes"][1]["supported"] for r in rows
        ),
        "results": rows,
    }
