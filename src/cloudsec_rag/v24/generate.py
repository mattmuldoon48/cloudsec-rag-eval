"""Fixed evidence comparisons. Neither reference answers nor review votes enter a prompt."""

from __future__ import annotations

import json
import time
from pathlib import Path

from ..v22.suite import check, digest
from ..v23.models import protocol as model_specs
from ..v23.models import read_jsonl, verify


def protocol(data):
    return json.loads((data / "v24/protocol.json").read_text(encoding="utf-8"))


def packets(data):
    cfg = protocol(data)
    rows = read_jsonl(data / "v24/packets.jsonl")
    check(digest(rows) == cfg["packets_sha256"], "Packet snapshot changed")
    check(
        [r["id"] for r in rows] == [key for ids in cfg["groups"].values() for key in ids],
        "Incorrect packet set",
    )
    return rows


def prompt(item, cfg):
    check(
        set(item) == {"id", "question", "context"} and len(item["context"]) == 5, "Expected 5 notes"
    )
    check(
        all(set(n) == {"id", "title", "text"} for n in item["context"]), "Unexpected context fields"
    )
    notes = "\n".join(f"[{i}] {n['title']}. {n['text']}" for i, n in enumerate(item["context"], 1))
    return (
        f"<|im_start|>system\n{cfg['instruction']}<|im_end|>\n"
        f"<|im_start|>user\nNotes\n{notes}\n\nQuestion\n{item['question']}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def plan(data, name):
    cfg = protocol(data)
    check(name in cfg["runs"], "Unknown model")
    spec = model_specs(data)["models"][name]
    check(spec["sha256"] == cfg["weights"][name], "Changed model weights")
    for item in packets(data):
        if not any(item["id"] in cfg["groups"][g] for g in cfg["runs"][name]):
            continue
        text = prompt(item, cfg)
        yield item, text, digest([name, cfg, item, text])


def generate(data: Path, name: str, folder: Path, output: Path, threads: int):
    import llama_cpp

    cfg = protocol(data)
    jobs = list(plan(data, name))
    check(1 <= threads <= 128, "Invalid number of threads")
    path = folder / f"{name}.gguf"
    verify(path, model_specs(data)["models"][name])
    output.mkdir(parents=True, exist_ok=True)
    target = output / path.with_suffix(".jsonl").name
    previous = read_jsonl(target) if target.exists() else []
    check(len(previous) <= len(jobs), "Unexpected record count")
    for (item, _, binding), r in zip(jobs, previous):
        check(
            r["id"] == item["id"]
            and r["binding"] == binding
            and r["runtime"] == llama_cpp.__version__
            and r["model"] == name
            and r["threads"] == threads,
            "Incompatible partial run",
        )
    if len(previous) == len(jobs):
        print("All planned responses already recorded")
        return
    llm = llama_cpp.Llama(
        model_path=str(path),
        n_ctx=2048,
        n_batch=512,
        n_threads=threads,
        n_threads_batch=threads,
        seed=cfg["seed"],
        n_gpu_layers=0,
        verbose=False,
    )
    with target.open("a", encoding="utf-8") as f:
        for i, (item, text, binding) in enumerate(jobs[len(previous) :], len(previous) + 1):
            check(
                len(llm.tokenize(text.encode(), add_bos=False, special=True)) + cfg["max_tokens"]
                <= 2048,
                "Prompt too long",
            )
            llm.reset()
            start = time.perf_counter()
            response = llm.create_completion(
                prompt=text,
                temperature=cfg["temperature"],
                max_tokens=cfg["max_tokens"],
                repeat_penalty=1.0,
                seed=cfg["seed"],
                stop=["<|im_end|>", "<|im_start|>"],
            )
            elapsed = time.perf_counter() - start
            choice = response["choices"][0]
            record = {
                "model": name,
                "id": item["id"],
                "runtime": llama_cpp.__version__,
                "threads": threads,
                "binding": binding,
                "answer": choice["text"].strip(),
                "tokens": response["usage"],
                "stop": choice["finish_reason"],
                "seconds": round(elapsed, 4),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{name} {i}/{len(jobs)} {item['id']} {elapsed:.2f}s", flush=True)
