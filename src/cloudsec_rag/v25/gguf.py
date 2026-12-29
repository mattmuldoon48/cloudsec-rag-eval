"""Pinned CPU checkpoint shared by the live server and the fixed-packet benchmark."""

from __future__ import annotations

import json
import time
from pathlib import Path

from ..v22.suite import check, digest, file_hash
from ..v23.models import read_jsonl
from .packets import config, question_text, snapshot


def verify(path, spec):
    check(
        path.stat().st_size == spec["size"] and file_hash(path) == spec["sha256"],
        "Incorrect checkpoint. See data/v25/protocol.json for the size and SHA-256.",
    )


def chatml(system, user):
    check(
        all(
            isinstance(t, str) and t.strip() and "<|" not in t and "|>" not in t and "\x00" not in t
            for t in (system, user)
        ),
        "Unsupported text in chat template",
    )
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def inputs(data):
    cfg = config(data)
    for item in snapshot(data):
        if item["id"] in cfg["paired"]:
            user = question_text(item["question"], item["context"])
            binding = digest([cfg, item, chatml(cfg["instruction"], user)])
            yield item, user, binding


class LocalQwen:
    name = "Qwen3.5 9B · Q4_K_M"
    location = "local"

    def __init__(self, data: Path, folder: Path, threads: int = 6):
        import llama_cpp

        self.cfg = config(data)
        path = folder / "qwen9.gguf"
        check(1 <= threads <= 128, "Invalid number of threads")
        verify(path, self.cfg["model"])
        self.runtime = llama_cpp.__version__
        self.threads = threads
        self.llm = llama_cpp.Llama(
            model_path=str(path),
            n_ctx=4096,
            n_batch=512,
            n_threads=threads,
            n_threads_batch=threads,
            n_gpu_layers=0,
            seed=self.cfg["seed"],
            verbose=False,
        )

    def generate(self, system, user, max_tokens):
        prompt = chatml(system, user)
        check(1 <= max_tokens <= 512, "Unsupported generation length")
        check(
            len(self.llm.tokenize(prompt.encode(), add_bos=False, special=True)) + max_tokens
            <= 4096,
            "Question and evidence exceed the model context",
        )
        self.llm.reset()
        started = time.monotonic()
        result = self.llm.create_completion(
            prompt=prompt,
            temperature=self.cfg["temperature"],
            max_tokens=max_tokens,
            seed=self.cfg["seed"],
            repeat_penalty=1.0,
            stop=["<|im_end|>", "<|im_start|>"],
        )
        elapsed = time.monotonic() - started
        choice = result["choices"][0]
        return {
            "runtime": self.runtime,
            "threads": self.threads,
            "answer": choice["text"].strip(),
            "seconds": round(elapsed, 4),
            "tokens": result["usage"],
            "stop": choice["finish_reason"],
        }

    def complete(self, system, user, max_tokens):
        r = self.generate(system, user, max_tokens)
        if r["stop"] != "stop" or not r["answer"]:
            raise RuntimeError("Incomplete model response.")
        return r["answer"]


def generate_study(data, folder, out, threads):
    provider = LocalQwen(data, folder, threads)
    jobs = list(inputs(data))
    target = out / "qwen9.jsonl"
    old = read_jsonl(target) if target.exists() else []
    check(len(old) <= len(jobs), "Unexpected extra generations")
    for row, (item, _, key) in zip(old, jobs):
        check(
            row["id"] == item["id"]
            and row["binding"] == key
            and row["threads"] == threads
            and row["runtime"] == provider.runtime
            and row["model"] == "qwen9",
            "Incompatible partial run",
        )
    out.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        for i, (item, user, key) in enumerate(jobs[len(old) :], len(old) + 1):
            record = provider.generate(
                provider.cfg["instruction"], user, provider.cfg["max_tokens"]
            )
            row = {"id": item["id"], "model": "qwen9", "binding": key, **record}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(jobs)} {item['id']} {row['seconds']:.2f}s", flush=True)
