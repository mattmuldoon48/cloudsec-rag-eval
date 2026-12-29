# CloudSecRAG V2.3

The application searches 555 local summaries of AWS, Azure, Google Cloud and NIST publications. It shows excerpts, the ranked notes and links to the underlying documents. It also lets you inspect a controlled comparison of three local language models.

## Try the demo

Open `reports/runs/v23/app.html` from the archive in a browser. Choose an example, switch between Adaptive, 5 notes and 10 notes, and select a citation to open the source. The six examples contain saved hybrid results. For custom questions the standalone file uses a simpler keyword search and a separate depth heuristic. The local server below runs the full hybrid model on any question.

On **Benchmark**, switch between the two ticket groups. Select any of the 12 model examples to see its reference, the five notes, each model’s answer and both AI reviews. These synthetic cases and unverified model outputs are evaluation material. Check the linked provider documentation before using the summaries to make operational decisions.

## Replay without model downloads

Use Python 3.12 from the project root. After dependency installation the commands below run offline. The tracked evaluation vectors are sufficient even in a source-only checkout.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-v21.txt -e . 'pytest>=8.4,<9'
python -m pytest -q
python scripts/benchmark_v23.py --out reports/runs/replay23
python scripts/evaluate_v23.py --out reports/runs/replay23/generation.json
python scripts/app_v23.py --export reports/runs/replay23/app.html
python scripts/gate_v23.py data/v23/baseline.json reports/runs/replay23/adaptive.json --max-mean-words 510
python scripts/gate_v23.py data/v23/transfer-baseline.json reports/runs/replay23/transfer-adaptive.json --max-mean-words 420
```

The two gates in [CI](../.github/workflows/ci.yml) reject any previously complete ticket becoming incomplete, a lower mean recall or excess mean context length. The word limits allow roughly 3% growth above the saved runs. A negative control using `reports/runs/replay23/5.json` as the candidate for the first gate should exit with code 1 and list 17 lost tickets. The [gate guide](gate_v23.md) covers optional latency, cost and answer checks. The validator compares like-for-like inputs. A changed corpus or split needs its own reviewed baseline.

## Run full hybrid search

```bash
python -m pip install -c constraints-v21.txt -r requirements-v21.txt
python scripts/setup_v21_model.py
python scripts/app_v23.py
```

The [MiniLM setup](cloudsec_v21.md) uses npm or a locally supplied archive. Open [the local app](http://127.0.0.1:8765/) in a browser. The service binds to loopback and needs no model API key. It serves a read-only search interface. Example selection loads a saved result. Press **Search** to recompute it live. Stop with Ctrl+C. For a local API call, POST a JSON object with `question` and `depth` to `/api/search`. Supply depth as one of the strings `"adaptive"`, `"5"` or `"10"`.

Run the optional timing check separately.

```bash
python scripts/benchmark_v23.py --time --out reports/runs/timing23
python scripts/gate_v23.py data/v23/baseline.json reports/runs/timing23/timed.json --max-p95-ms 1000 --max-mean-cost-usd 0
```

The measured run matched all 120 offline rankings and context word counts. The 95th percentile was **68.3 ms** for a warmed single-query CPU search including encoding and excerpt selection. This excludes HTTP, startup and generation. The reported zero cost means no metered model API requests. It excludes hardware, energy and the work of developing the benchmark. Timing depends on the host.

## What the retrieval experiment measures

Each synthetic support ticket specifies two or three source IDs. A complete result retrieves every required ID. Mean recall averages the fraction of required IDs retrieved per ticket. An equivalent passage under another ID receives no credit. Context length counts whitespace-separated words in all returned titles and bodies. The interface highlights just the top three excerpts, even when more notes are returned.

| Policy | Original 60 | V2.2 60 | Combined recall | Combined mean words | V2.3 new 36 | New mean words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 notes | 43 | 52 | 89.9% | 229.8 | 32 | 199.2 |
| 8 notes | 47 | 57 | 94.3% | 364.9 | 34 | 326.7 |
| 10 notes | 51 | 59 | 96.2% | 453.6 | 35 | 407.1 |
| 11 notes, exploratory | 53 | 59 | 96.9% | 497.2 | 35 | 450.4 |
| Adaptive | 52 | 60 | 96.8% | 496.3 | 35 | 408.5 |
| 15 notes | 54 | 60 | 97.6% | 672.2 | 35 | 621.0 |

The 120 existing tickets were known before this experiment. The adaptive rule saved 26% of the average words compared with a fixed 15, while losing two complete tickets. Those were `challenge_aws_008` and `challenge_azure_009`. The fixed 11 comparison was added after seeing the average word budget. It tied adaptive retrieval overall, with one different success on each side. This experiment gives little reason to choose a more complex rule for a fixed-budget system.

Three agents wrote [36 additional questions](../data/v23/tickets) after training, with 12 per cloud provider and an even split of two- and three-source questions. All 90 required notes differ from those required by earlier tickets, though the notes were already indexed. The same ticket, `transfer_gcp_002`, defeated all depths through 15. The search located Policy Analyzer and missed the two sources on propagation and troubleshooting. Adaptive and fixed ten found the same 35 complete tickets, averaging 408.5 and 407.1 words respectively. These synthetic questions have no human validation and do not establish performance on customer traffic.

### Fitting the depth rule

The [frozen protocol](../data/v23/protocol.json) fixes the development objective, eligible depths, initial evaluation vectors and model comparison. The [release manifest](../data/v23/manifest.json) records later artifacts, including the new split. Training reuses 661 of the 1,000 V2.1 development questions after excluding overlapping evidence sets, shared evidence pairs and close wording relative to the original challenge. Ranking uses all 555 notes. Ticket answers and test labels never enter the decision features.

Three logistic regressions use 17 features derived from the query, ranking scores and method agreement to estimate the risk of missing evidence at depths 5, 8 and 10. The estimates are constrained to be nonincreasing as depth grows. The first depth with estimated risk at most 0.07 wins, otherwise the search returns 15. This threshold was chosen using five folds grouped by required source set, minimizing context words while retaining at least 98% of development successes possible at depth 15. The held-out fold predictions retained 620 of 632 such cases. The final models used all 661 eligible questions. On the 120 existing tickets the rule selected 5, 8, 10 and 15 notes on 28, 23, 11 and 58 tickets respectively.

To reproduce training, use the archive’s V2.1 development cache or install MiniLM first. The output defaults to a separate file so the frozen policy remains unchanged.

```bash
python scripts/train_v23.py --out reports/runs/replay23/refit.json
```

## Answer quality on identical evidence

The 12 [review tickets](human_v23.md) include four per provider, six requiring two sources and six requiring three. The selection deliberately includes retrieval misses. Nine of the 12 five-note packets contained all required IDs. Each generator saw the same ordered V2.2 hybrid notes and question. The prompt omitted the reference answer. Temperature was zero, seed 410, with at most 160 output tokens and a 2,048-token context. Templates accommodate the checkpoints’ reasoning format.

| Local model | Fully correct and supported | All claims supported | Passed and cited all required IDs | Hit output cap |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B, saved V2.2 output | 0/12 | 1/12 | 0/12 | 0 |
| Qwen2.5 1.5B Instruct | 1/12 | 3/12 | 0/12 | 3 |
| Qwen3 4B Instruct 2507 | 4/12 | 7/12 | 3/12 | 0 |

Two independent AI reviewers received separately shuffled queues without model names, a reference answer, the five available notes and the [same rubric](../data/v22/rubric.md). They agreed on 35/36 grades and 34/36 support judgments. Both had to mark the answer correct and supported for it to pass. Citation coverage separately checks bracketed numeric IDs and rejects out-of-range references in the last pass column. It cannot determine whether each individual claim is properly cited. Three larger-model passes met the citation condition. The sample is too small for broad model rankings. The baseline responses came from an earlier run and local jobs shared resources, so their elapsed times are unsuitable as a speed comparison. This pilot isolates model behavior on fixed evidence. It leaves open whether supplying adaptive context improves generation.

### Reproduce local generation or conduct a new review

Model weights are excluded. The optional setup downloads about 3.6 GB from the public model URLs in the protocol and verifies file lengths and SHA-256 hashes. Building the CPU binding may require CMake and a C++ compiler. Alternatively place the exact files in `data/indexes/v23-models` as `qwen15.gguf` and `qwen4.gguf`, then use `--verify-only` on the setup command.

```bash
python -m pip install -c constraints-v21.txt -r requirements-v22.txt
python scripts/setup_v23_models.py qwen15 qwen4
python scripts/models_v23.py qwen15 --out reports/runs/new23
python scripts/models_v23.py qwen4 --out reports/runs/new23
python scripts/evaluate_v23.py --records reports/runs/new23 --export reports/runs/blind23
```

For a second assessment of the saved responses omit `--records`. Use an empty destination that does not yet exist. Give each reviewer the rubric and only their own queue (`a.jsonl` or `b.jsonl`). Save one JSON object per candidate in `votesa.jsonl` and `votesb.jsonl` in the exported directory. Each object has a string `tag`, a `grade` from the rubric, a boolean `supported` and a one-sentence `reason`. The [saved votes](../data/v23/generation) illustrate the format. The identifiers bind the reviewer, reference, inputs and entire response record, including timing. A new run needs new reviews even if the generated text matches.

```bash
python scripts/evaluate_v23.py --records reports/runs/new23 --votes reports/runs/blind23 --out reports/runs/new23/generation.json
```

## Human review status

**0 of 12 reference answers reviewed by a person.** The [review workflow](human_v23.md) is separate from AI grading. Open `reports/runs/v23/review.html`, verify the linked publications and export the decisions. Only approved or corrected records enter the verified subset. The original tickets and saved scores remain unchanged.

```bash
python scripts/human_v23.py import --decisions /path/to/download.json --out reports/runs/v23/reviewer01
```

The source-only patches include everything for benchmark replay, the answer assessment and the search demo export. The review form rebuild and import also use the V2.2 retrieval report. It is bundled in the archive or can be reproduced following the [V2.2 guide](cloudsec_v22.md).
