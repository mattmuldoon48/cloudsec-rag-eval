# CloudSecRAG V2.5

## Start with the evidence

Open `reports/runs/v25/site/index.html` from the release archive in a browser with JavaScript enabled. The same page is available as the standalone HTML file.

1. Choose an example and switch between **Excerpts** and **Saved AI answer**. Select a numbered citation to see the exact text supplied to the model. Each saved example uses its original five notes.
2. In **Benchmark → Local models**, choose ticket 2 or 5. Compare the two reviews of the very same 4B answer with the earlier V2.4 reviews shown below it.
3. In **Retrieval depth**, select tickets 18 and 20 to see what the assistant missed with five notes. The evidence list marks where the additional context begins.

New queries on the static page use browser keyword search over 555 notes. The examples and evaluation results are saved. The local app combines keyword and semantic search for new questions and can optionally generate a fresh answer. Check the linked documentation before using any recommendation. The corpus is a snapshot, and its summaries and reference answers can contain errors.

## Results and limitations

The [comparison design](../data/v25/protocol.json), [additional retrieval design](../data/v25/depth-study.json) and input digests were fixed before their respective runs. V2.5 scores 72 candidate answers on 36 synthetic questions. Twelve of the answers come from V2.4. The 24 additional questions bring the combined V2.4 and V2.5 total to 48 distinct scored questions. These questions have appeared in earlier retrieval evaluations. The six demo questions and all live queries are excluded.

| Run | Questions | Complete evidence | Passed | Supported | Cited all required sources | Passed with those citations | Format passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 4B | 12 | 10 | 3 | 9 | 9 | 3 | 11 |
| Qwen3.5 9B | 12 | 10 | 1 | 5 | 9 | 1 | 5 |
| Assistant with five notes | 24 | 22 | 22 | 24 | 22 | 22 | 24 |
| Assistant with adaptive depth | 24 | 24 | 24 | 24 | 24 | 24 | 24 |

Two AI reviewers per comparison group graded anonymous, shuffled answers using the [rubric](../data/v22/rubric.md), the question, reference answer and supplied notes. Each answer received two judgments. Human validation is pending. Writing style may reveal the model and reviewers could see the number of notes. Agreement between AI reviewers does not establish correctness.

- **Complete evidence** requires every reference note in the model input. A **pass** requires both reviewers to mark the answer fully correct and supported. **Supported** alone allows incomplete advice.
- **Citation coverage** checks whether the bracketed numbers include all required notes without an out-of-range reference. **Format** checks for a valid citation on every substantive line and, when available, a normal stop. Neither verifies that a specific citation entails a claim.
- Each comparison uses its own questions and generation budget. Compare within the two rows of an experiment. Exact two-sided McNemar probabilities use only questions where the pass outcome changed. These small experiments support further investigation.

### Local checkpoints

We took tickets ending in 001 and 012 per cloud from each V2.4 group. This gives four cases per cloud, split evenly overall between questions requiring two and three sources. Qwen3 4B Instruct 2507 used its saved revised-prompt outputs. Qwen3.5 9B ran locally from the pinned [Q4_K_M checkpoint](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5). Both used the same five ranked notes, question, V2.4 revised instruction, temperature zero, seed 410 and a 160-token output cap. We retained that instruction for comparability despite its earlier regression.

The model family, size, chat template, threads and context window differ. The 9B run used llama-cpp-python 0.3.38, eight CPU threads, a 4,096-token window and disabled reasoning. The earlier 4B run used six threads and a 2,048-token window. All 12 new generations stopped normally. Raw timing is machine-specific. This comparison cannot isolate the effect of size.

The 9B model gained one pass and lost three relative to 4B (exact p = 0.625). Both cited the full reference set on nine questions. For example, the larger model omitted a separate root-key decision in ticket 1. Model reviewers agreed on the grade on 23/24 answers and support on 22/24.

Replaying the V2.4 votes on exactly these 12 unchanged 4B answers gives 1/12. Fresh reviewers gave 3/12. The two changed decisions concern CodeBuild and Google Cloud access. The app shows both sets of reasons. This variation is as large as the observed gap between models. We keep generation optional and retain the excerpt view.

### Additional questions and depth

The other 24 questions comprise transfer IDs 003 through 010 for each cloud. Six independent assistant sessions handled eight questions each. Each received a shuffled batch with anonymous keys, the shared instruction, questions and numbered notes. Generators did not see the references or target source IDs. The assistant had a different inference budget from either local model, with no enforced 160-token cap. Two independent reviewer sessions per condition saw only that condition's candidates. All 48 grade pairs and support pairs agreed.

Both conditions used the same ranking. Adaptive retrieval selected five notes seven times, eight notes five times, ten notes four times and fifteen notes eight times. Separate generations on the seven identical inputs had no change in pass status. Mean evidence length, counted as whitespace-delimited title and body words, rose from 198.54 to 395.21.

| Additional pass | Missing evidence at five | Rank | Selected depth |
| --- | --- | ---: | ---: |
| Ticket 18 · transfer_gcp_004 | Host and service projects in Shared VPC | 9 | 15 |
| Ticket 20 · transfer_gcp_006 | Extracting distributions from Cloud Logging | 7 | 15 |

Both missing sources would also appear at fixed ten. We did not generate answers at fixed ten in this comparison. The result was two gains and zero losses (exact p = 0.5). It leaves open whether a simpler rule achieves the same answer quality with less text. The 24/24 result applies only to this assistant sample.

## Offline replay

Run from the project root with Python 3.12. Installation needs a package source. The evaluation, export and planning commands run from the checked-in files without credentials, inference or network access. Use a fresh output directory each time.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-v21.txt -e . 'pytest>=8.4,<9'
python -m pytest -q
out=reports/runs/replay25
python scripts/evaluate_v25.py --out "$out"
python scripts/app_v25.py --export "$out/app.html"
python scripts/bundle_v25.py --input "$out/app.html" --out "$out/site"
python scripts/plan_aws_v25.py --site "$out/site" > "$out/aws-plan.json"
```

The scorer checks the frozen digests, reruns hybrid rankings with cached vectors, validates token counts and matches votes to exact candidate records. The output `study.json` contains ticket-level grades, citation checks, changed decisions and paired comparisons. The static bundler checks the export against a new render and adds script and style hashes. The [AWS guide](aws_v25.md) explains the separate CloudFront and private S3 template. The offline plan creates no resources. Keep the full project and raw records outside any public web root.

## Local hybrid search and optional generation

The following setup adds the CPU encoder. The download helper uses npm or accepts a local archive. See [retrieval setup](cloudsec_v23.md) for details.

```bash
python -m pip install -c constraints-v21.txt -r requirements-v21.txt
python scripts/setup_v21_model.py
python scripts/app_v25.py
```

Open [the local app](http://127.0.0.1:8765/). Stop it with Ctrl+C before starting another provider on that port. For the optional local model, install the CPU runtime and download the 5.68 GB GGUF. The helper checks its byte count and SHA-256. For manual setup place the pinned file at `data/indexes/v25-models/qwen9.gguf` and run the helper with `--verify-only`. Weights are excluded from the release.

```bash
python -m pip install -c constraints-v21.txt -r requirements-v22.txt
python scripts/setup_v25_model.py
python scripts/app_v25.py --enable-live --provider gguf --threads 8
```

Search for a custom question, then choose **Generate answer**. Search by itself never calls the generator. The server retrieves its own notes and permits one generation at a time. A live answer uses a separate prompt and up to 320 output tokens. The recorded benchmark does not measure this live configuration. Canceling stops the browser from waiting. A submitted generation may still finish.

The app withholds abstentions, malformed citations, lines without shared terms and some unsupported numbers. These checks can reject valid answers or miss false claims. Source excerpts remain available. The loopback service is intended for a single user. Do not expose it to the internet or enter secrets. See the [provider guide](providers_v25.md) for Ollama and the optional remote OpenAI path. Remote requests require a launch flag and a confirmation for each answer. The adapters were tested with mocked HTTP responses. The pinned GGUF was exercised through the real browser and local server.

## Repeat generation and independent grading

The following optional commands use the installed GGUF and create fresh files. A new generation may differ across hardware and runtimes. Reusing the six existing assistant batches isolates the change to the local model.

```bash
run=reports/runs/repeat25
python scripts/models_v25.py --threads 8 --out "$run"
cp data/v25/records/fixed?.jsonl data/v25/records/adaptive?.jsonl "$run/"
python scripts/evaluate_v25.py --records "$run" --blind reports/runs/blind25
```

To repeat the assistant experiment, first run `python scripts/evaluate_v25.py --questions reports/runs/jobs25`. Give each of six independent sessions only `instruction.txt` and one batch file. Put its JSONL results in the run directory under the same filename, with only `key` and `answer` on each line. Export fresh blind jobs after updating those records.

Give a separate reviewer each of `a.jsonl` and `b.jsonl` in each group with that group's rubric alone. Save `votesa.jsonl` and `votesb.jsonl` beside the corresponding jobs in `local`, `fixed` and `adaptive`. Each line needs the exact `tag`, a `grade` of correct, partial, incorrect or abstained, a Boolean `supported` and a short `reason`. Score the new records separately from the published results.

```bash
python scripts/evaluate_v25.py --records "$run" --votes reports/runs/blind25 --out "$run/results"
```

## Optional browser verification

Install Playwright and Chromium. The static test uses the offline replay output. The consent check intercepts all HTTP requests and simulates success and failure. The final command requires the running local GGUF server and intentionally generates one answer on desktop. Both views are checked at widths of 1,280 and 390 pixels.

```bash
python -m pip install playwright
python -m playwright install chromium
python scripts/smoke_v25.py --page reports/runs/replay25/site/index.html
python scripts/smoke_consent_v25.py --page reports/runs/replay25/app.html
python scripts/smoke_v25.py --port 8765 --exercise-local-model
```
