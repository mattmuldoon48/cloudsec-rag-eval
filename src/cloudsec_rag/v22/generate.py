"""Run a deterministic side-by-side generation comparison on five identical notes."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .suite import check, digest, file_hash

MODELS = {
    "qwen": {
        "name": "Qwen3 0.6B · Q4_K_M",
        "sha256": "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
        "bytes": 396705472,
        "packages": [f"tripilot-model-qwen-part-{i}@0.1.0-alpha.1" for i in range(1, 6)],
        "member": "package/artifacts/weights.part",
    },
    "tinyllama": {
        "name": "TinyLlama Chat 1.1B · IQ2_XXS",
        "sha256": "9ee11adf737960ff06123d5c4fba24d12c5b05ba460a7afa88950fbf2b61add0",
        "bytes": 322591712,
        "packages": [f"slaunt-model-tinyllama-1b-part{i}@0.1.0" for i in range(1, 3)],
        "member": "package/model.part",
    },
}

SYSTEM = (
    "You are a cloud support assistant. Use only the five notes below. Answer every part of the "
    "question in plain English. Cite each fact with the note number in brackets, like [2]. "
    "If a detail is missing, say so. Keep the entire answer under 80 words."
)


def verify(name, path):
    spec = MODELS[name]
    check(
        path.stat().st_size == spec["bytes"] and file_hash(path) == spec["sha256"],
        f"Wrong model file for {name}",
    )


def prompt(name, packet):
    check(
        set(packet) == {"id", "question", "context"} and len(packet["context"]) == 5,
        "Expected one question and five notes",
    )
    check(
        all(set(n) == {"id", "title", "text"} for n in packet["context"]),
        "Unexpected context fields",
    )
    notes = "\n".join(
        f"[{i}] {n['title']}. {n['text']}" for i, n in enumerate(packet["context"], 1)
    )
    contents = f"Notes\n{notes}\n\nQuestion\n{packet['question']}"
    if name == "qwen":
        return (
            f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{contents}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    if name == "tinyllama":
        return f"<|system|>\n{SYSTEM}</s>\n<|user|>\n{contents}</s>\n<|assistant|>\n"
    raise ValueError("Unknown generator")


def binding(name, item, settings):
    return digest([MODELS[name]["sha256"], settings, item, prompt(name, item)])


def generate(name: str, model_dir: Path, packets: list, settings: dict, path: Path, threads: int):
    import llama_cpp

    model_file = model_dir / f"{name}.gguf"
    verify(name, model_file)
    check(threads > 0 and name in settings["models"], "Invalid runtime or model")
    answerer = llama_cpp.Llama(
        model_path=str(model_file),
        n_threads=threads,
        n_threads_batch=threads,
        n_gpu_layers=0,
        n_ctx=2048,
        n_batch=512,
        seed=settings["seed"],
        verbose=False,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep partial runs resumable only for the exact same packets, model, settings and runtime.
    prior = []
    if path.exists():
        prior = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    check(len(prior) <= len(packets), "Extra generation records")
    with path.open("a", encoding="utf-8") as stream:
        for i, item in enumerate(packets):
            signature = binding(name, item, settings)
            if i < len(prior):
                rec = prior[i]
                check(
                    rec["binding"] == signature
                    and rec["id"] == item["id"]
                    and rec["model"] == name
                    and rec["runtime"] == llama_cpp.__version__
                    and rec["threads"] == threads,
                    "Stale generation file",
                )
                continue
            text = prompt(name, item)
            size = len(answerer.tokenize(text.encode(), add_bos=name == "tinyllama", special=True))
            check(size + settings["max_tokens"] <= 2048, f"Input too long for {item['id']}")
            answerer.reset()
            start = time.perf_counter()
            result = answerer.create_completion(
                prompt=text,
                max_tokens=settings["max_tokens"],
                temperature=settings["temperature"],
                repeat_penalty=1.0,
                seed=settings["seed"],
                stop=["<|im_end|>", "</s>", "<|user|>", "<|system|>", "<|im_start|>"],
            )
            elapsed = time.perf_counter() - start
            choice = result["choices"][0]
            rec = {
                "id": item["id"],
                "model": name,
                "binding": signature,
                "runtime": llama_cpp.__version__,
                "threads": threads,
                "answer": choice["text"].strip(),
                "stop": choice["finish_reason"],
                "tokens": result["usage"],
                "seconds": round(elapsed, 4),
            }
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{name} {i + 1}/{len(packets)} {item['id']} {elapsed:.2f}s", flush=True)
