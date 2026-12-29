# CloudSecRAG experiment archive

[Project overview](../README.md) · [V2.6 results and reproduction](cloudsec_v26.md) · [Original vector pipeline](evaluation.md)

Use this guide to trace a result to its question set, source notes and evaluation procedure. The studies change the corpus, prompts and review conditions. Compare scores within a study unless the inputs and grading procedure match.

| Study | Question |
| --- | --- |
| [V2.5](#v25-live-generation) | How did the local checkpoints compare when both received the same five notes? |
| [V2.4](#v24-answer-review) | Can a response cite evidence correctly and still miss part of the question? |
| [V2.3](#v23-adaptive-retrieval) | When can search stop retrieving more notes? |
| [V2.2](#v22-corpus-expansion) | What changed when the index grew from 102 to 555 notes? |
| [V2.1](#v21-neural-reranking) | Did reranking improve on hybrid retrieval? |
| [V2](#v2-multi-source-retrieval) | How often did lexical search find all the required evidence? |
| [V1](evaluation.md#eval-coverage) | What did two extra chunks add to the original vector search? |

## V2.5 live generation

Search 555 source notes, open the cited evidence, and inspect 72 candidate answers to 36 synthetic questions. The standalone site runs in the browser. The local Python app adds hybrid retrieval and optional generation with a pinned GGUF model, Ollama or OpenAI. Search works without sending a prompt to a generator.

| Experiment | First condition | Second condition | What changed |
| --- | --- | --- | --- |
| Local checkpoints on 12 questions | Qwen3 4B passed 3/12 | Qwen3.5 9B passed 1/12 | One gain and three losses with the same five notes |
| Retrieval depth on 24 other questions | Assistant with five notes passed 22/24 | Assistant with adaptive depth passed 24/24 | Two gains, with mean evidence length rising from 199 to 395 words |

An answer passed only when both AI reviewers judged it correct and supported. Two identical 4B answers changed from failing to passing under fresh review. The samples are small, the assistant used a different generation budget, and human review is pending. **Live generation stays off by default.**

[Run the app and reproduce the results](cloudsec_v25.md) · [Configure optional providers](providers_v25.md) · [Preview the static AWS deployment](aws_v25.md) · [Study records](../data/v25)

## V2.4 answer review

The search app lets you inspect an answer alongside the exact notes the model saw. Its benchmark compares **72 responses to 24 synthetic questions**. Two blinded AI reviewers graded each response. Six other questions demonstrate saved answers and interactive citations.

**The prompt revision failed the regression check.** On the same 12 questions, the original Qwen3 4B outputs passed once under fresh review. The revision passed zero times, although both reviewers judged eight answers supported. The distinction matters when a user asks for several decisions and the answer covers only some of them. The original outputs had passed four times in the V2.3 pilot. The app shows the three changed assessments and the reviewers’ reasons.

On the other 12 questions, Qwen2.5 1.5B passed 0/12 and Qwen3 4B passed 2/12 using the same revised prompt. The exploratory assistant comparison passed 9/12 on the first group and 10/12 on the second with a different inference budget. These are AI grades on small samples. Human review is pending.

The full hybrid search retrieved all required notes on **112/120** existing tickets and **35/36** newer ones. The standalone browser’s keyword search completed **101/120** and **32/36** using its adaptive setting. Custom queries return excerpts with source links. The demo keeps generated answers separate from live retrieval.

[Run V2.4 and inspect the evaluation](cloudsec_v24.md) · [Prepare the static site](hosting_v24.md) · [Frozen packets and judgments](../data/v24)

## V2.3 adaptive retrieval

A learned rule chooses 5, 8, 10 or 15 notes for each question. It recovered every required source on **112 of 120 existing tickets**, up from 95 at a fixed five. A fixed 11 notes matched that score at almost the same average context length. On **36 new tickets** written after the rule was frozen, adaptive retrieval and a fixed ten both completed 35.

| Context | Existing tickets complete | Mean words | New tickets complete | Mean words |
| --- | ---: | ---: | ---: | ---: |
| Fixed 5 | 95/120 | 230 | 32/36 | 199 |
| Fixed 10 | 110/120 | 454 | 35/36 | 407 |
| Fixed 11, exploratory | 112/120 | 497 | 35/36 | 450 |
| Adaptive | 112/120 | 496 | 35/36 | 409 |
| Fixed 15 | 114/120 | 672 | 35/36 | 621 |

Answer quality remains a separate problem. With the same five notes on 12 selected tickets, two blinded AI reviewers agreed that **4 of 12** Qwen3 4B answers were fully correct and supported. Three also cited all required notes. The search app shows source excerpts with links. Its Benchmark tab lets you compare all 36 model answers and inspect the reviews.

[Run the app and reproduce V2.3](cloudsec_v23.md) · [Regression checks](gate_v23.md) · [Review reference answers](human_v23.md) · [Frozen evaluation data](../data/v23)

## V2.2 corpus expansion

I froze the V2.1 reranker, expanded the index from **102 to 555 source notes** and reran the original 60 tickets. Then I evaluated 60 new tickets that rely on 150 previously unseen notes. A complete search returns **every required note** within the top five.

| Retrieval method | Original tickets, 102 notes | Same tickets, 555 notes | New tickets, 555 notes |
| --- | ---: | ---: | ---: |
| Hybrid | **52/60** | 43/60 | **52/60** |
| Frozen neural reranker | 51/60 | **44/60** | **52/60** |
| MiniLM alone | 41/60 | 28/60 | **52/60** |
| Rank fusion | 48/60 | 36/60 | 48/60 |
| BM25 | 46/60 | 31/60 | 47/60 |

Adding 453 notes displaced required evidence on nine original tickets for hybrid search. In a follow-up, retrieving ten notes brought that result back to 51/60 and increased average context from 261 to 497 words. The new tickets differ in content and difficulty, so only the original tickets support a before-and-after comparison.

Two AI reviewers independently graded each of 180 responses to the new tickets. With the same five hybrid notes, **4/60 Qwen3 0.6B answers and 0/60 TinyLlama 1.1B answers** were judged both fully correct and supported by both reviewers. An exploratory assistant comparison scored 53/60 under different runtime constraints. These are synthetic tickets, and the small local models were heavily quantized. Live search returns source text and links so users can inspect the evidence.

[Reproduce the experiment](cloudsec_v22.md) · [New source notes](../data/v22/sources) · [New tickets](../data/v22/tickets) · [Review rubric](../data/v22/rubric.md) · [Frozen responses and votes](../data/v22/reviews)

## V2.1 neural reranking

I evaluated nine retrieval methods on 1,000 development questions and 60 separately written synthetic support tickets. All methods search the same 102 notes derived from AWS, Azure, Google Cloud and NIST publications. A complete result retrieves **every source required for the answer**.

| Method | Complete on development, top 5 | Complete on tickets, top 3 | Complete on tickets, top 5 |
| --- | ---: | ---: | ---: |
| Lexical rank fusion | 832/1,000 | 38/60 | 48/60 |
| MiniLM alone | 843/1,000 | 25/60 | 41/60 |
| Hybrid search | 910/1,000 | 42/60 | **52/60** |
| Fine-tuned neural reranker | **922/1,000** | **44/60** | 51/60 |

At depth five, hybrid search recovered seven tickets missed by rank fusion and lost three. The tuned network did best at depth three. One ticket separates the two leading methods at depth five, so a larger unseen sample would help choose between them.

[Experiment, setup and limitations](cloudsec_v21.md) · [Additional questions](../data/v2/expansion) · [Frozen AI answer reviews](../data/v2/reviews/answers.jsonl)

## V2 multi-source retrieval

Can retrieval find **all** the evidence a question requires? The [V2 experiment](cloudsec_v2.md) ranks 102 short, source-linked notes from AWS, Azure, Google Cloud and NIST. It includes 300 development questions and 60 separately written support tickets. Run it offline after [setup](cloudsec_v2.md#reproduce-the-experiment).

```bash
python scripts/benchmark_v2.py --challenge
```

Open `reports/runs/v2/report.html` to compare five methods, filter by cloud or required source count, and inspect each missed note. At depth five, reciprocal rank fusion averaged **91.94% recall** on the tickets and found **all required sources for 48 of 60**. The tickets are synthetic and share a corpus with the development set. These results measure retrieval coverage.

[Methodology and results](cloudsec_v2.md) · [Source notes](../data/v2/sources) · [Development questions](../data/v2/cases) · [Challenge tickets](../data/v2/challenge)
