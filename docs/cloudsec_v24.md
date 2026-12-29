# CloudSecRAG V2.4

The same answer can cite a real document and still contradict it. This release separates retrieving evidence, following the answer format and answering the user correctly. It compares two prompts on one group of questions and two local models on another.

## Try it

Open `reports/runs/v24/app.html` from the archive in a browser with JavaScript enabled. On mobile, download the HTML and open it in a browser that can execute local scripts.

- Select **Example questions** and choose one of six saved hybrid searches. Change the retrieval depth, then open the saved answer and select a numbered citation. The source panel switches to the exact five notes supplied to the generator.
- Enter your own question to search the 555 summaries. The standalone version uses a browser keyword index. The local Python server combines semantic and keyword ranking. Both show source excerpts for custom queries. Neither sends questions to a model API.
- Open **Benchmark**. Compare the two prompts and the two models. Each ticket shows the reference, original notes, candidate answers and explanations from both AI reviewers. The search benchmark below it compares browser and hybrid retrieval.

Treat the generated examples as test data. Some of the benchmark responses are wrong. The summaries are derived from public documentation and may age. Check the original publications before relying on the advice.

## Two small controlled comparisons

The [generation protocol](../data/v24/protocol.json) and [ordered model inputs](../data/v24/packets.jsonl) were fixed before generation. One question and five notes constitute one packet. The inputs contain neither reference answers nor gold source labels. Replaying the experiment checks that the packet matches a fresh top-five hybrid ranking for each scored ticket.

| Comparison | Questions | Constant | Changed |
| --- | --- | --- | --- |
| Prompt | 12 selected V2.2 tickets from the V2.3 pilot | Qwen3 4B Instruct 2507, exact five notes, output limit | V2.3 prompt versus more explicit, separately cited decisions |
| Local model | 12 V2.3 transfer tickets, numbers 001, 002, 011 and 012 per provider | Revised prompt, exact five notes, output limit | Qwen2.5 1.5B Instruct versus Qwen3 4B Instruct 2507 |

Each set has four AWS, four Azure and four Google Cloud questions, six requiring two notes and six requiring three. The five notes contained all expected sources for 9/12 and 10/12 questions respectively. The data are synthetic and previously used in retrieval evaluations. Five packets lack at least one required ID. Other notes may cover similar facts. These samples are too small and specialized to estimate production accuracy. The model comparison changes model family as well as size.

The earlier Qwen3 4B answers are frozen V2.3 outputs. The new local runs use Q4_K_M checkpoints, temperature 0, seed 410, a 2,048-token window and 160 generated tokens at most. The two new local runs shared CPU resources. The host used six threads for Qwen3 4B and two for Qwen2.5 1.5B. The earlier run used four. Generation outputs can vary across runtimes and thread counts. Timing is recorded for audit only.

A [supplementary comparison](../data/v24/supplement.json) adds assistant responses on the same packets. It was added after local generation began. Two separate assistant sessions each received half the shuffled questions, numbered notes and the revised instruction. Neither received the answers, labels or other candidates. They had a different inference budget without the local 160-token enforcement. The assistant is an exploratory reference and the sample cannot establish a fair speed or cost comparison.

## What the scores mean

Each of the 24 scored questions has three candidates. Two independent AI reviewers per group received different shuffled orders with anonymous keys. Each saw the same reference, five notes and [rubric](../data/v22/rubric.md). Reviewers graded all 72 responses, including a fresh assessment of the original 12 outputs. The earlier pilot’s scores are preserved separately. The grading does not establish human agreement. Model and writing style may still be recognizable.

- **Pass** requires both AI reviewers to agree the answer is fully correct and supported by the five notes.
- **Supported** requires both to agree on support, even if the answer is incomplete.
- **Passed with citations** adds a separate numerical check for all required note IDs and no out-of-range references. This does not prove each sentence follows from its particular citation.
- **Format** checks for valid citations on every substantive line, malformed markers, empty responses, abstention and known token-limit stops. The assistant has no recorded completion status. For its answers this check covers syntax only.

The saved report contains per-ticket gains and losses, agreement and a two-sided exact McNemar test on discordant local-model outcomes. The test is descriptive because of the selected samples. A candidate losing any earlier success fails the strict answer gate, even if it gains other successes. A failed candidate remains available for inspection.

## Results

| Group | Candidate | Passed | Supported | Passed with citations | Format passed |
| --- | --- | ---: | ---: | ---: | ---: |
| Prompt | 4B, original | 1/12 | 6/12 | 1/12 | 12/12 |
| Prompt | 4B, revised | 0/12 | 8/12 | 0/12 | 9/12 |
| Prompt | Assistant, exploratory | 9/12 | 12/12 | 8/12 | 12/12 |
| Model | 1.5B, revised | 0/12 | 1/12 | 0/12 | 8/12 |
| Model | 4B, revised | 2/12 | 7/12 | 2/12 | 10/12 |
| Model | Assistant, exploratory | 10/12 | 12/12 | 10/12 | 12/12 |

The revised prompt lost one previously passing answer and gained none. The strict gate caught the loss on `fresh_aws_001`. The revised response treated an existing root access key as valid, contradicting its source. Nine revised answers passed the line-by-line citation-format check, and none passed the full quality check. There is no evidence of an accuracy improvement in this comparison.

**Reviewer sensitivity.** The exact same 12 earlier answers had passed 4/12 in V2.3 and 1/12 in the new review. The three changed judgments concerned the details a validator must check, a cross-provider exception and the process for requesting temporary access. Use **Compare prompts** and the three ticket buttons to inspect the differences. Both sets of judgments are preserved. The new result reflects reviewer variation on unchanged text.

**Prompt comparison.** The second local candidate gained 0 and lost 1 of 12 cases relative to the first. Two-sided exact p = 1.000. Reviewers agreed on the grade for 31/36 responses and support for 36/36.

**Model comparison.** The second local candidate gained 2 and lost 0 of 12 cases relative to the first. Two-sided exact p = 0.500. Reviewers agreed on the grade for 36/36 responses and support for 35/36.

Across the two sets, the revised local 4B candidate passed 2/24, including the complete citation requirement on both. The exploratory assistant passed 19/24, with all required citations on 18/24. It passed 18 of the 19 cases with all required IDs in the packet. One additional pass, `fresh_gcp_002`, relied on the available text despite a missing required ID. On `fresh_aws_012` the assistant had all the source material, yet one reviewer found a missing remediation step. These mismatches illustrate why ID coverage alone cannot establish answer quality.

### Search on custom questions

The browser and local server have separate benchmarks. The browser numbers come from running the exact [JavaScript keyword search](../src/cloudsec_rag/v24/keywords.mjs) under Node on all 156 tickets, bypassing every saved example. The server numbers use the [V2.3 hybrid evaluation](cloudsec_v23.md). The two adaptive settings use different rules. The browser chooses depth using relative keyword scores. The hybrid system uses the fitted depth rule. Lower context length can reduce coverage.

| Method | All required notes on 120 existing tickets | Mean words | All required notes on 36 newer tickets | Mean words |
| --- | ---: | ---: | ---: | ---: |
| Browser, 5 | 84 | 231 | 29 | 203 |
| Browser, 10 | 101 | 455 | 32 | 405 |
| Browser, adaptive | 101 | 362 | 32 | 348 |
| Hybrid, 5 | 95 | 230 | 32 | 199 |
| Hybrid, 10 | 110 | 454 | 35 | 407 |
| Hybrid, adaptive | 112 | 496 | 35 | 409 |

## Saved example policy

The six unscored examples have 12 additional generated responses. Their two AI reviewers received the question and notes without a reference answer. Their [separate rubric](../src/cloudsec_rag/v24/examples.py) requires support by the cited notes and allows a clear statement of a gap in the evidence. If the local response passes the format check and both reviewers, it is displayed. Otherwise the same checks apply to the assistant response. If neither qualifies, the app withholds the answer and offers source excerpts. The selected response names its origin. These checks cannot guarantee accuracy.

All six examples use the assistant fallback. None of the six local 4B answers qualified for display. These examples remain separate from the 24 scored tickets.

The [human review form](human_v23.md) remains separate. No person has reviewed the 12 reference answers through that workflow. Human decisions are never bundled into the public site.

## Reproduce offline

Start from the project root with Python 3.12. Model weights and API credentials are unnecessary for replay. Node is needed only to recompute browser metrics. The release was tested with Node 24.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-v21.txt -e . 'pytest>=8.4,<9'
python -m pytest -q
python scripts/evaluate_v24.py --out reports/runs/replay24
python scripts/benchmark_browser_v24.py --out reports/runs/replay24/browser --check
python scripts/app_v24.py --export reports/runs/replay24/app.html
python scripts/bundle_v24.py --input reports/runs/replay24/app.html --out reports/runs/replay24/site
```

To inspect why prompt changes passed or failed the regression check, run the following. It exits with code 1 if the revision lost a previously correct answer. Code 2 indicates invalid input.

```bash
python scripts/gate_v23.py reports/runs/replay24/paired-previous.json reports/runs/replay24/paired-revised.json --require-answers
```

### Local hybrid search and site checks

Install the [pinned MiniLM encoder](cloudsec_v21.md) for custom semantic search. The setup uses npm or a local archive.

```bash
python -m pip install -c constraints-v21.txt -r requirements-v21.txt
python scripts/setup_v21_model.py
python scripts/app_v24.py
```

Open [the local app](http://127.0.0.1:8765/). The Python server binds only to loopback. For a static release, see the [hosting guide](hosting_v24.md). The site archive contains only `index.html` and `_headers`. The full project includes source code and raw evaluation data. Keep it separate from the public site directory.

The optional browser test uses Playwright and a local Chromium installation. Run it from another terminal with the server running to test both modes.

```bash
python -m pip install playwright
python -m playwright install chromium
python scripts/smoke_v24.py --page reports/runs/replay24/site/index.html
python scripts/smoke_v24.py --port 8765
```

### New generations and independent reviews

The optional setup downloads about 3.6 GB of weights and verifies the two pinned checksums. See [V2.3 setup](cloudsec_v23.md) for manual installation.

```bash
python -m pip install -c constraints-v21.txt -r requirements-v22.txt
python scripts/setup_v23_models.py qwen15 qwen4
python scripts/models_v24.py qwen4 --out reports/runs/new24 --threads 6
python scripts/models_v24.py qwen15 --out reports/runs/new24 --threads 2
python scripts/evaluate_v24.py --source reports/runs/new24 --export reports/runs/blind24
```

The last command creates separate `paired`, `transfer` and `examples` folders. Give each independent reviewer the rubric and only their own queue in the relevant folder. Store their answers in `votesa.jsonl` and `votesb.jsonl` beside those queues. Each line contains `tag`, `grade`, `supported` as a boolean, and `reason`. The tag binds a reviewer to the input and entire response record. Even identical generated text with different timing requires fresh votes. Reusing the saved 30 assistant responses keeps that exploratory comparison stable. To inspect their input-only queues use `--group assistant --export reports/runs/assistant24`.

```bash
python scripts/evaluate_v24.py --source reports/runs/new24 --votes reports/runs/blind24 --out reports/runs/new24-replay
```

The scoring command grades the two benchmark groups. The released app verifies the example votes separately and reads its pinned data from `data/v24`. Replays in other directories leave the released scores unchanged.
