# CloudSecRAG

[**Try the live demo**](https://cloudsecrag-evaluation.jetbeacon33.chatgpt.site/) · [**Compare 240 graded answers**](https://cloudsecrag-evaluation.jetbeacon33.chatgpt.site/#benchmark) · [Reproduce the study](docs/cloudsec_v26.md)

[![CI](https://github.com/mattmuldoon48/cloudsec-rag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/mattmuldoon48/cloudsec-rag-eval/actions/workflows/ci.yml)

**When does a cloud security assistant need more evidence?** CloudSecRAG tests whether a retrieval-augmented generation (RAG) system finds the right source notes, answers every part of a question and cites the evidence behind each claim.

Search **555 notes** drawn from AWS, Azure, Google Cloud and NIST publications. The public demo runs keyword search in your browser and includes saved answers and reviews. The local Python app adds hybrid search and optional generation.

## Try one case

In the [benchmark](https://cloudsecrag-evaluation.jetbeacon33.chatgpt.site/#benchmark), select **See a change · Ticket 12**. An AWS team asks about snapshot retention, incremental backups and project billing. Both answers cover snapshots. Only the adaptive search reaches **note 11**, which explains how to activate cost allocation tags. Click the citation to read the evidence.

## V2.6 results

| Experiment | Baseline | Alternative | What changed |
| --- | --- | --- | --- |
| Retrieval depth on 108 questions | Fixed ten notes · 99/108 passed | Adaptive · 100/108 passed | One extra pass for 9.2% more evidence words |
| Qwen3.5 9B on 12 other questions | Original · 1/12 passed | Structured · 5/12 passed | Valid citation formatting rose from 5/12 to 12/12 |

The retrieval comparison held the ranking constant and varied how many notes the assistant saw. The one extra pass gives little evidence of a general advantage. The local experiment changed the prompt, decoding grammar and output limit together. Seven structured answers still failed despite valid citation syntax.

All 120 questions are synthetic. Two AI reviewers graded each answer against a reference and the supplied evidence. A pass required both to judge it correct and supported. Human validation is pending. The experiments use different questions and generation budgets, so compare results within each row.

## Replay the benchmark

Use Python 3.12 on Linux from the repository root. After installation, the replay uses checked-in vectors, answers and judgments. It runs offline without API keys or model downloads.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-v21.txt -e . 'pytest>=8.4,<9'
python scripts/evaluate_v26.py --out reports/runs/replay26
python scripts/release_v26.py --site reports/runs/replay26/site
python -m pytest -q
```

Open `reports/runs/replay26/site/index.html` to explore the results or inspect `reports/runs/replay26/study.json` for per-question grades. The site builder requires a new output directory. To check an existing build, repeat the release command with `--verify-only`.

## How it works

1. [Hybrid retrieval](src/cloudsec_rag/v23/engine.py) combines lexical and semantic matching. A learned rule selects 5, 8, 10 or 15 ranked notes for each question.
2. [Question packets](src/cloudsec_rag/v26/packets.py) capture the exact evidence supplied under each condition. The [study records](data/v26/) include the protocol, saved responses and anonymized reviews.
3. [Evaluation](src/cloudsec_rag/v26/study.py) checks citation coverage, reviewer agreement and changes in pass status. [CI](.github/workflows/ci.yml) runs tests, replays the studies and checks for retrieval regressions.

## Guides

- [Study design, local search and reproduction steps](docs/cloudsec_v26.md)
- [Structured local generation](docs/structured_v26.md) and [optional providers](docs/providers_v25.md). Live generation is off by default.
- [Earlier retrieval and generation experiments, V2–V2.5](docs/experiments.md)
- [Original OpenAI evaluation pipeline, V1](docs/evaluation.md)

The source notes summarize documentation at a point in time. Check the linked publications before changing a cloud environment.
