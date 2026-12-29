# CloudSecRAG V2.6

## Explore the comparison

Open `reports/runs/v26/site/index.html` in the full release, or open the standalone HTML file. Choose **Compare 240 graded answers**.

- **Retrieval depth** compares ten notes with a learned stopping rule. Select **See a change** to go to AWS ticket 12. Read both answers, then click citation 11 on the adaptive answer. The required billing note landed just beyond the fixed cutoff.
- **Local model** compares two ways of generating text from the same checkpoint. Use **Any failure** to examine an incomplete answer even if its citations look plausible.
- The cloud selector recalculates the scorecards. The outcome filter narrows only the ticket list. Source numbers refer to the exact text and order supplied for that answer.
- **Search** offers six saved examples and a browser keyword search over 555 summary notes. Custom text stays in the browser on the static site. Linked publications open externally. The local Python server adds hybrid retrieval and optional generation.

The corpus is a snapshot. Summaries, reference answers and AI judgments may contain mistakes. Check original publications before using guidance. No human accuracy measurement is available.

## What changed at ten notes?

The primary comparison uses all 108 tickets from the V2.3 existing set absent from the V2.4 and V2.5 scored groups. It covers 36 AWS, 36 Azure and 36 Google Cloud questions, evenly split within each cloud between requests that require two sources and three. Across V2.4, V2.5 and V2.6, all 156 distinct questions in the existing and transfer sets now have scored answers. Earlier retrieval and generation experiments used some of these questions. They are synthetic, and this is a retrospective comparison.

| Cloud | Fixed ten passes | Adaptive passes | Fixed mean words | Adaptive mean words |
| --- | ---: | ---: | ---: | ---: |
| AWS | 32/36 | 33/36 | 435 | 435 |
| Azure | 33/36 | 33/36 | 458 | 478 |
| Google Cloud | 34/36 | 34/36 | 475 | 581 |
| All | 99/108 | 100/108 | 456 | 498 |

For each question, the first strategy always supplied ten hybrid results. The second supplied a prefix of the same ranking using the frozen V2.3 policy. It selected 5, 8, 10 and 15 notes on 25, 21, 10 and 52 questions respectively. Mean evidence size includes titles and bodies and excludes instructions and the question. Token usage and billing require separate measurements.

The adaptive strategy used 53,795 evidence words, up from 49,258, an increase of 9.2%. It gained one pass and lost none. The exact two-sided McNemar p-value is 1.0. The experiment gives little evidence of an overall advantage for either strategy. Fixed ten is a useful baseline when prompt length matters. The single difference came from ticket 12, where the relevant AWS cost allocation note ranked eleventh. Both approaches failed the same eight remaining questions. The ten pairs with identical inputs had identical pass outcomes, though wording could vary.

### How we collected and scored answers

The [protocol](../data/v26/protocol.json) records fingerprints for the selection, corpus, questions, reference answers, evidence, ranked inputs and rubric. Six separate AI assistant sessions each received 36 shuffled questions, six for each combination of provider and strategy. The two conditions for a given question were always assigned to different sessions. Generators received anonymous keys, numbered notes, a question and the V2.4 revised instruction. They received no references or evidence labels. No paid model API was called for these results. The assistant sessions have no pinned runtime or enforced local token cap.

Two separate AI reviewer sessions per batch received different anonymous orderings. They graded each response against the same reference and only the notes supplied to that candidate. The reviewers could infer the strategy from the number of notes in some cases. Review sessions can share biases with each other and with generators. They agreed on all 216 grades and support flags. The archive records all judgments, including failures. For this sample the pass indicator matched retrieval completeness on every response. The rubric and references are closely tied to the retrieved material. This agreement is a reason to validate on independent human-written questions.

- A **pass** requires both reviewers to mark an answer correct and supported. A partial answer can be entirely supported. All 216 assistant answers received two supported votes. Seventeen still omitted a requested detail.
- **Complete evidence** means the supplied note IDs contain every required ID for the question. **Full citations** checks for the required sources in the answer's bracketed references and no out-of-range numbers.
- **Format** checks valid citations on each substantive line and normal completion where recorded. Every assistant answer passed the format check. These mechanical checks cannot establish factual accuracy or the relevance of individual citations.
- A **gain** or **loss** counts a change in pass status for a matched question. Cloud breakdowns are descriptive. The tests use only the discordant pairs.

## Local generation experiment

The structured strategy passed **5/12** questions, compared with **1/12** for the saved original answers under fresh review. Four questions gained a pass and none lost one (exact two-sided p = 0.125). Both reviewers agreed on the grade on 21 of 24 candidates and on support on all 24. The new review pair judged six baseline answers supported, up from five at V2.5, while the baseline pass count remained one. These small samples do not establish a reliable improvement on unseen questions.

| Qwen3.5 9B run | Passed | Supported | Full citations | Format passed |
| --- | ---: | ---: | ---: | ---: |
| Original | 1/12 | 6/12 | 9/12 | 5/12 |
| Structured | 5/12 | 7/12 | 9/12 | 12/12 |

The local model improved its citation formatting, yet seven well-formed answers still failed. Five of those failures occurred even with all required notes present. For example, on local ticket 1 the structured answer applied the wrong rule for a root key. The search app therefore keeps generation off by default and retains direct access to the notes.

The local comparison uses the 12 V2.5 questions, each with the identical five notes in their original order. The Qwen3.5 9B Q4_K_M weights are unchanged. V2.6 requires a note number before each short claim, restricts generation with a JSON grammar and raises the output limit from 160 to 256 tokens. A deterministic renderer inserts the numbered citations. This measures the entire configuration change. The [structured generation guide](structured_v26.md) describes all settings and failure handling. These local results and the 108-question assistant results use different questions and inference budgets.

## Reproduce the results offline

Run the following in the project root with Python 3.12. Only installation needs a package source. Evaluation recomputes the rankings from stored vectors, matches the answer keys to the prompts, verifies the local records and checks the anonymous vote tags. No checkpoints, API keys or cloud account are required. Choose a fresh output directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-v21.txt -e . 'pytest>=8.4,<9'
python -m pytest -q
out=reports/runs/replay26
python scripts/evaluate_v26.py --out "$out"
python scripts/app_v26.py --export "$out/app.html"
python scripts/release_v26.py --site "$out/site" > "$out/aws-plan.json"
python scripts/release_v26.py --site "$out/site" --verify-only
```

Open `study.json` for per-ticket decisions, individual reasons, source coverage, agreement counts, cloud breakdowns and paired statistics. The V2.6 static builder regenerates a clean offline page and adds inline script and style hashes. The verification command rejects edits, symlinks and extra files. It also prints a dry-run plan for the existing [CloudFront and S3 template](../infra/aws-v25/site.json). To adapt the [AWS guide](aws_v25.md), use the V2.6 site path and replace the V2.5 planner command with `python scripts/release_v26.py --verify-only`, retaining any `--site` and `--checksum` flags. The demo uses separate static hosting. No AWS resources are required.

## Local search and opt-in generation

Install the [V2.5 retrieval and GGUF prerequisites](cloudsec_v25.md) before using the corresponding mode. Use the server only on loopback. Start just one command at a time, then open [the local page](http://127.0.0.1:8765/).

```bash
python scripts/app_v26.py
python scripts/app_v26.py --enable-live --provider structured --threads 8
```

The first command serves hybrid search. The second adds a local model. The original `gguf` option remains available. The [provider guide](providers_v25.md) also applies with `app_v26.py` for Ollama or explicitly confirmed remote OpenAI generation. Searching alone never starts generation. The live prompt and filtering checks differ from the benchmark. An accepted answer can still be inaccurate.

## Repeat the assistant study or evaluate another model

```bash
python scripts/evaluate_v26.py --questions reports/runs/jobs26
python scripts/evaluate_v26.py --blind reports/runs/blind26
```

The first command exports the six question batches with their common instruction. Give each session only the instruction and one batch. Write one JSON object per line with the input `key` and an `answer` in `a0.jsonl` through `a5.jsonl`. The second command exports anonymized review jobs for the **recorded** answers. For a new run supply `--answers PATH` and optionally `--structured PATH` at export and evaluation time. Choose a fresh review directory. Use `--part 0` through `--part 5` or `--part local` with `--blind` to export just one batch.

A provider runner can also populate the same six answer files. Its default is a plan with zero requests. The following example assumes a local Ollama model is already installed.

```bash
python scripts/provider_v26.py --provider ollama --model qwen3.5:9b --out reports/runs/other26
```

Use `--execute` only when ready. It permits one request by default. `--max-calls` can raise that limit up to 216 per invocation. Repeating a command resumes a matching validated prefix. Run a single writer per output directory. An error stops the invocation without retrying. Verify Ollama's daemon settings for local-only inference. Remote OpenAI use requires both `--execute` and `--allow-remote` and can incur charges. It transmits the question, numbered notes and instructions. Unsuccessful requests may also be billable. No provider results are included in the published assistant scores.

For each review directory, give separate reviewers only the supplied rubric and either `a.jsonl` or `b.jsonl`. Save their `votesa.jsonl` and `votesb.jsonl` beside the jobs. Each line requires the exact `tag`, a `grade` of correct, partial, incorrect or abstained, a Boolean `supported` and a specific one-sentence `reason`. A new run requires fresh reviews. Pass `--votes PATH` to the evaluator with the same answer paths and a new `--out`. Preserve provider metadata and label separate runs with the model used.

## Optional browser checks

Install Playwright and Chromium for these checks. The first two use the replay above and a fully intercepted remote-consent test. The last command requires an enabled local model and intentionally submits one question.

```bash
python -m pip install playwright
python -m playwright install chromium
python scripts/smoke_v26.py --page reports/runs/replay26/site/index.html
python scripts/smoke_consent_v25.py --page reports/runs/replay26/app.html
python scripts/smoke_v26.py --port 8765 --exercise-local-model
```
