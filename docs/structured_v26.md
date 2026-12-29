# A structured answer experiment with the local 9B model

## Question

Can the same Qwen3.5 9B checkpoint give better supported, complete answers if it selects evidence before composing each claim? This experiment changes the prompt, output format and output budget together. A valid citation can still point at an irrelevant note. The primary measure is the number of answers both reviewers judge correct and supported.

## Design

The [frozen settings](../data/v26/structured.json) describe one attempt per question, using the same 12 tickets, five ordered notes per ticket and pinned checkpoint as the [V2.5 comparison](cloudsec_v25.md). The generator receives a general instruction, numbered notes and the user question. It has no access to the reference answer, evidence labels, prior model answers or review decisions through the prompt.

The old run allowed 160 output tokens. The new run allows 256 tokens to accommodate JSON. Both use temperature zero, seed 410 and eight CPU threads. The [implementation](../src/cloudsec_rag/v26/structured.py) uses the V2.5 Qwen chat template, a 4,096-token context and llama-cpp-python 0.3.38. A decoding grammar permits an empty array or up to six objects. Each object selects a note number first, then supplies one claim. A deterministic renderer adds the bracketed number after each claim.

The model can omit a decision or state a false claim even when its output is perfectly formed. Each claim gets only one source, which can make a conclusion requiring multiple sources harder to express. The longer cap, different instruction and decoding constraint prevent attributing a score change to the grammar alone. This small reused sample cannot establish performance on new questions.

## Replay without inference

From the project root in the installed Python environment, validate all [recorded generations](../data/v26/structured.jsonl).

```bash
python -c 'from pathlib import Path; from cloudsec_rag.v26.structured import checked; print(len(checked(Path("data"))))'
python -m pytest -q tests/test_v26_structured.py
```

Replay checks each job against its packet, prompt, settings and expected order. It validates runtime metadata, token counts and rendered output. The original JSON text is preserved alongside the rendered answer, stop reason, timing, usage and status. An empty array yields an abstention. Malformed or capped responses also render as `INSUFFICIENT EVIDENCE` with a separate status. Every attempt stays in the denominator. The local live adapter rejects malformed or incomplete responses so the search app can retain the excerpts.

## Repeat locally

Follow the [V2.5 local runtime setup](cloudsec_v25.md) to install the optional CPU runtime and verify the pinned weights. Generation from frozen packets does not need the encoder.

```bash
python scripts/models_v26.py --threads 8 --out reports/runs/repeat26/structured.jsonl
```

Use `--models` to specify a different directory containing `qwen9.gguf`. Choose a new output file for an independent run. The command resumes a validated prefix when the target already exists. A completed file only triggers validation. Different machines can yield different answers and timings. New outputs need fresh review.
