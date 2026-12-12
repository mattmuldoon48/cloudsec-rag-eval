# cloudsec-rag-eval

[![CI](https://github.com/mattmuldoon48/cloudsec-rag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/mattmuldoon48/cloudsec-rag-eval/actions/workflows/ci.yml)

How many chunks should a cloud security assistant retrieve before answering? This Python project measures whether a RAG system finds the expected documents, pulls in unrelated material and supports its answers with citations. It includes a local vector index, OpenAI embeddings and generation, a faithfulness judge, and a regression gate.

## Eval Coverage

Retrieving five chunks instead of three raised mean document recall from **90.67% to 97.33%** on 25 questions. The estimated run cost rose **40.1%**. The fifth chunk brought an unrelated CloudTrail source into a question about NIST incident coordination (`official_q25`). The original aggregate thresholds passed. The updated gate flags this specific regression.

| Chunks | Mean document recall | Questions missing a source | Avoidance checks passed | Questions with synthetic evidence | Estimated run cost |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [3](reports/examples/official_notes_2026-05-25_summary.md) | 90.67% | 4/25 | 3/3 | 18/25 | $0.036722 |
| 4 (offline replay) | 94.67% | 2/25 | 3/3 | 24/25 | Unmeasured |
| [5](reports/examples/official_notes_top5_2026-05-25_summary.md) | 97.33% | 2/25 | 2/3 | 25/25 | $0.051440 |

The [questions](data/eval_sets/cloudsec_official_notes_eval_v1.jsonl) target short notes derived from AWS IAM, AWS CloudTrail and NIST SP 800-61 Rev. 3. Both runs searched a **mixed corpus** of three such notes and three synthetic samples. The synthetic evidence column counts questions where at least one retrieved chunk came from a sample. Only three questions explicitly label unrelated documents.

The [top-3 run](reports/examples/official_notes_2026-05-25_retrieval.json) and [top-5 run](reports/examples/official_notes_top5_2026-05-25_retrieval.json) both recorded a mean judge faithfulness score of 1.0. Their average phase times were 3,401.76 ms and 2,873.90 ms respectively. The [evaluation protocol](docs/eval_protocol.md) explains the small sample, phase timings and approximate cost formula.

**What to test next.** Four chunks recovered every expected document on the same 23 questions as five chunks. The fifth chunk improved partial coverage on the remaining two. The four-chunk result comes from truncating saved rankings. A fresh run would be needed to measure answer quality, latency and cost at that depth.

## Replay the comparison offline

After [installing dependencies](#setup), run these commands from the repository root. They need no model credentials, index build or network connection.

```bash
BASE=reports/examples/official_notes_2026-05-25_retrieval.json
CANDIDATE=reports/examples/official_notes_top5_2026-05-25_retrieval.json
python scripts/replay_retrieval.py "$CANDIDATE" --k 4
python scripts/compare_runs.py "$BASE" "$CANDIDATE"
```

Run the stricter gate to see the regression. This command **intentionally exits 1** and identifies `official_q25` and `aws_cloudtrail_official_notes`.

```bash
python scripts/check_regression.py "$BASE" "$CANDIDATE"
```

## Architecture

- `scripts/` - CLI entry points for ingest, indexing, question answering, evals, report export, run comparison, and regression checks
- `src/cloudsec_rag/` - modular pipeline code for schemas, config, ingestion, chunking, embeddings, retrieval, generation, evaluation, metrics, and reports
- `configs/` - named experiment configs for retrieval/chunking/prompt variants
- `data/raw_docs/` - local markdown source notes
- `data/doc_manifest.json` - source metadata, including whether docs are official-source notes or synthetic samples
- `data/eval_sets/` - JSONL eval questions with expected doc IDs, expected answer points, and optional avoided doc IDs
- `data/processed/` and `data/indexes/` - generated local artifacts, ignored by git
- `prompts/` - answer-generation and faithfulness-judge prompts
- `reports/runs/` and `reports/summaries/` - generated JSON, Markdown, and CSV reports, ignored by git
- `reports/examples/` - sanitized checked-in example reports that support the README metrics
- `docs/eval_protocol.md` - methodology notes for sources, recall@k, faithfulness scoring, limitations, and expansion
- `.github/workflows/ci.yml` - CI test run plus regression-gate fixture

## Data Sources

The repo includes two kinds of local docs:

- Synthetic starter docs, clearly marked as non-official. These support the starter eval set and should not be treated as AWS, NIST, or production guidance.
- Concise official-source notes based on public AWS and NIST pages. These support the current 25-question README metrics.

The official-source notes are intentionally short local summaries with source URLs, not full copies of upstream documentation. See `docs/eval_protocol.md` for the full eval methodology and limitations.

Official-source note references:
- AWS IAM best practices: https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html
- AWS access key guidance: https://docs.aws.amazon.com/IAM/latest/UserGuide/securing_access-keys.html
- AWS CloudTrail guide: https://docs.aws.amazon.com/awscloudtrail/latest/userguide/cloudtrail-user-guide.html
- AWS CloudTrail Insights: https://docs.aws.amazon.com/en_en/awscloudtrail/latest/userguide/logging-insights-events-with-cloudtrail.html
- NIST SP 800-61 Rev. 3: https://csrc.nist.gov/pubs/sp/800/61/r3/final

## Setup

Run the setup and demo commands from the repository root (`cloudsec-rag-eval/`). The application loads `.env` from the current working directory, and relative data, prompt, index, and report paths—including paths inside experiment JSON files—are resolved from that directory, not from the config file's directory. Passing an absolute `--config` path does not change this; switch to the repository root before running the scripts.

Create a virtual environment with Python 3.11+. The example selects `python3.11` explicitly to avoid an older `python3` default; substitute another installed compatible Python 3 interpreter if needed, and check its version before creating the environment:

```bash
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install pytest
```

If you prefer Poetry:

```bash
poetry install
```

`poetry install` does not activate its environment in your current shell. For the Python commands below and in linked documentation, use `poetry run python` instead of `python`, including `poetry run python -m pytest`. For example, check the question CLI without an API call:

```bash
poetry run python scripts/ask.py --help
```

For live model calls, copy the example environment file. Skip this step for the offline replay.

```bash
cp .env.example .env
```

Set your OpenAI API key in `.env`. The model names shown in `.env.example` match the application defaults:

```bash
OPENAI_API_KEY=
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_GENERATION_MODEL=gpt-4.1-mini
```

Model selection comes from `OPENAI_EMBEDDING_MODEL` and `OPENAI_GENERATION_MODEL` in your environment or `.env`, falling back to the defaults above. Passing `--config` does not pin either model: experiment JSON files control chunking, retrieval depth, and index/eval/prompt paths, and reject model fields. Keep the embedding model the same when building and querying an index; after changing `OPENAI_EMBEDDING_MODEL`, rebuild each affected index before running `ask.py` or `run_eval.py`.

### Experiment configuration precedence

For chunking, retrieval depth, and index/eval/prompt paths, precedence is: **non-null experiment JSON value > process environment > `.env` > built-in default**. An omitted field or explicit JSON `null` inherits the base setting; it does not reset that setting to its default.

For example, with `TOP_K=7` in the process environment:

| Experiment JSON | Resolved `top_k` |
| --- | ---: |
| `{"top_k": 2}` | 2 |
| `{"top_k": null}` | 7 |
| `{}` | 7 |

Without a JSON, environment, or `.env` override, `top_k` is `3`. `experiment_name` is an exception to omitted-field inheritance: any supplied config that omits it sets the name to `"default"`, even if `EXPERIMENT_NAME` was set. Specify the name explicitly to keep report filenames meaningful.

Base environment/`.env` settings are validated before the JSON overlay, so a config cannot repair an invalid base value. The merged settings are validated again, including the requirement that chunk overlap be smaller than chunk size.

### Data sent to OpenAI

“Local” describes the pipeline and saved artifacts, not local model execution. Building an index sends every chunk's text to OpenAI for embedding. Querying a nonempty index also sends the question for embedding. With the bundled prompts, answer generation sends the question and retrieved chunk text, including document titles and source paths; evaluation's faithfulness judge additionally receives the generated answer.

The request pipeline does not automatically redact sensitive content. Before using a custom corpus, remove secrets and confidential material from documents, questions, titles, and paths unless their transmission is authorized. Use the [offline chunk and evidence preview](docs/eval_protocol.md#preview-chunk-text-and-evidence) to inspect source content before making model calls.

## Demo Commands

Build a mixed-corpus index for the official-notes question set with the following command.

```bash
python scripts/build_index.py --config configs/official_notes.json
```

`build_index.py` runs ingestion itself; a separate `ingest_docs.py` run is optional for inspecting local output without API calls. The build rewrites `data/processed/docs.jsonl` and `data/processed/chunks.jsonl`, then rebuilds from the raw documents and manifest—not those processed files. Every build requests embeddings for all chunks; there is no incremental embedding cache. For this config, it writes `chunks.jsonl`, `embeddings.npy`, and `index_config.json` under `data/indexes/official_notes/`, replacing existing files there.

Before writing index artifacts, `save_index` validates the incoming chunk IDs and embedding shape, numeric type, finiteness, and row count. Rejected chunk/vector data leaves an existing index unchanged and does not create a new index directory. This protection does not roll back the build's earlier processed-data writes, and reportable filesystem or serialization failures during the subsequent index writes are not transactional.

Ask a cited question:

```bash
python scripts/ask.py "How can IAM least privilege and CloudTrail auditing work together to reduce cloud security risk?" --config configs/official_notes.json
```

The CLI prints the answer first, then the retrieved source list used for citation review:

```text
=== Answer ===
...answer text with citations like [1]...

=== Sources ===
[1] data/raw_docs/aws_iam_official_notes.md (score=0.812)
```

The source `score` is cosine similarity (`1 - cosine distance`) between the query and each retrieved chunk. Use it to rank evidence within the same index and embedding model; it is not calibrated confidence and should not be compared across experiments with different embedding models.

Retrieval selects up to `top_k` nearest chunks, limited by the number of indexed chunks—not `top_k` distinct documents. Multiple numbered sources can therefore show the same file. There is no minimum similarity cutoff: even zero- or negative-similarity chunks can be returned and passed to answer generation. The CLI does not reject an out-of-corpus question or skip generation based on relevance, so a populated source list does not establish that the corpus can answer it.

`ask.py` is a generation demo, not an evaluation run: it performs no citation checks or faithfulness judging and saves no eval report. `=== Sources ===` lists every retrieved chunk, including chunks the answer never cites. For scored results, add the question and its expected evidence to an eval set and run `run_eval.py` with that set configured; this generates a new answer rather than grading the earlier CLI answer. See [eval-set configuration](docs/eval_protocol.md) for the input format and validation command.

A good cited answer should stay inside the retrieved evidence, cite the source notes it used, and say when the local corpus is insufficient. Treat uncited operational advice as a review finding, not as validated guidance.

Run the official-source eval:

```bash
python scripts/run_eval.py --config configs/official_notes.json
```

By default, the eval command writes a timestamped JSON report under `reports/runs/` and prints the saved report path; review aggregate retrieval, faithfulness, latency, and estimated-cost metrics in that JSON or in exported summaries. Generated full reports stay local; only sanitized examples should be committed.

To store full reports outside the checkout, set `RUN_REPORTS_DIR` in the process environment or `.env`. Replace this example with your chosen directory:

```bash
RUN_REPORTS_DIR="/absolute/path/to/private-runs" \
  python scripts/run_eval.py --config configs/official_notes.json
```

The destination is created when the report is saved. This setting is not an experiment JSON field and does not redirect indexes or exported summaries; use `export_report.py --output-dir` separately for exports.

The report's `config.chunk_size` and `config.chunk_overlap` come from the loaded index's recorded build settings, not the current evaluation settings. Changing those settings without rebuilding does not rechunk the index. If the index metadata omits either value, that report field is JSON `null` (unknown), rather than an inferred default. `config.top_k` still describes the current evaluation's retrieval request.

Run the top-5 retrieval experiment:

```bash
python scripts/build_index.py --config configs/official_notes_top5.json
python scripts/run_eval.py --config configs/official_notes_top5.json
```

Compare the two saved runs. Replace each quoted placeholder below with the path printed by its `run_eval.py` command: use the `official_notes` run as the baseline and the `official_notes_top5` run as the candidate. Evaluation does not create files named `baseline.json` or `candidate.json`.

```bash
BASELINE_REPORT="reports/runs/run_official_notes_<timestamp>_<run_id>.json"
CANDIDATE_REPORT="reports/runs/run_official_notes_top5_<timestamp>_<run_id>.json"
python scripts/compare_runs.py "$BASELINE_REPORT" "$CANDIDATE_REPORT"
```

Check regression gates using the same saved reports. The historical 25-question comparison above exits with status 1 under the current gate.

```bash
python scripts/check_regression.py "$BASELINE_REPORT" "$CANDIDATE_REPORT"
```

Export a report, replacing the quoted placeholder with the saved report path printed by `run_eval.py`:

```bash
python scripts/export_report.py "reports/runs/run_official_notes_<timestamp>_<run_id>.json"
```

Exporting reads the saved JSON locally; it does not rerun the eval or make OpenAI calls. By default, it writes `reports/summaries/<report-stem>_summary.md` and `reports/summaries/<report-stem>_questions.csv`, where `<report-stem>` is the input filename without `.json`, and prints both paths. Missing output directories are created. Exporting the same filename stem to the same directory replaces those files, even if the input JSON came from a different directory.

In the Markdown table, pipes and line breaks in question IDs and missing answer points stay inside their cells. CSV quoting preserves embedded newlines and punctuation within exported cells, but list values are flattened:

- `expected_doc_ids`, `avoided_doc_ids`, `retrieved_doc_ids`, and `avoided_doc_ids_found` join entries with `, `.
- `missing_expected_points` joins entries with `; `.

These cells are not lossless arrays: `["iam, logs"]` and `["iam", "logs"]` both export as `iam, logs`. Delimiters inside an item are indistinguishable from list separators. Use the original JSON report for exact list membership, counts, or programmatic comparisons rather than splitting CSV cells.

Use `--output-dir` to choose another destination:

```bash
python scripts/export_report.py "reports/runs/run_official_notes_<timestamp>_<run_id>.json" \
  --output-dir reports/summaries/review
```

Sanitized checked-in examples are available under `reports/examples/`, including the current top-5 summary at `reports/examples/official_notes_top5_2026-05-25_summary.md`.

Keep checked-in examples tied to exported summaries from completed local runs. Before replacing one, verify the config name, eval set, top-k, and timestamp match the README metrics it supports.

## Adding Docs

Place markdown or text files in `data/raw_docs/`, then add metadata to `data/doc_manifest.json`.

Only `.md` and `.txt` files directly inside `data/raw_docs/` are loaded; subdirectories are not scanned. Each document ID is its filename without the extension, so the manifest entry below corresponds to `aws_iam_best_practices.md` (or `.txt`). IDs must be unique across source files and within the manifest: `guide.md` and `guide.txt` conflict. Every manifest ID must match a loaded, nonempty source file; whitespace-only files are skipped.

Example manifest entry:

```json
{
  "doc_id": "aws_iam_best_practices",
  "title": "AWS IAM Best Practices (sample)",
  "source_type": "sample",
  "source_url": null,
  "is_official": false,
  "notes": "Synthetic starter document for local evaluation. Not official AWS documentation."
}
```

Then run:

```bash
python scripts/ingest_docs.py
```

The loader skips `data/raw_docs/README.md` so folder instructions do not become retrieval evidence.

Rebuild each affected experiment index after changing raw docs, manifest metadata, chunk size, or chunk overlap. `ask.py` and `run_eval.py` read from the configured `data/indexes/` directory, so ingestion alone does not update the vectors used by demos or evals.

Before rebuilding, use the [offline chunk and evidence preview](docs/eval_protocol.md#preview-chunk-text-and-evidence) to inspect split passages and the text that can reach the models. It reads local documents and configuration without creating an index or making API calls.

### Ingest an alternate corpus

To ingest your own corpus without replacing the default processed files, prepare `data/custom_corpus/raw_docs/` and `data/custom_corpus/doc_manifest.json`. The manifest is a JSON object with a `documents` array containing entries like the example above. Use a manifest for that corpus: changing only the raw-docs directory still leaves the default manifest selected.

```bash
RAW_DOCS_DIR=data/custom_corpus/raw_docs \
DOC_MANIFEST_PATH=data/custom_corpus/doc_manifest.json \
PROCESSED_DIR=data/custom_corpus/processed \
python scripts/ingest_docs.py
```

These paths come from the process environment or `.env`, not experiment JSON. The command writes `docs.jsonl` and `chunks.jsonl` under the selected processed directory without model calls or index updates. For a later index build, supply the same three environment settings and select a separate `indexes_dir` in the experiment config to avoid replacing an existing index.

## Eval Report Contents

Each JSON report includes:

- `retrieval_recall_at_k`
- `average_faithfulness_score`
- `average_latency_ms`
- `estimated_cost_usd`
- per-question retrieved doc IDs
- avoided doc IDs and whether any were retrieved
- generated answer text
- citation checks
- missing expected answer points
- judge rationale and unsupported-claim notes

Exported summaries include a compact Markdown overview and a per-question CSV. The [committed examples](reports/examples/) contain summaries and ranked document IDs. Generated answers and full reports remain local by default.

For avoided-document pass rates, count only questions with configured `avoided_doc_ids`: unchecked questions also emit `True`, and zero configured checks means **not assessed**. See [interpreting avoided-document checks](docs/eval_protocol.md#interpreting-avoided-document-checks) for JSON and CSV counting rules.

## Regression Gates

`scripts/check_regression.py` compares a baseline run against a candidate run and exits non-zero if:

- recall delta is below the allowed threshold
- faithfulness delta is below the allowed threshold
- latency increase is above the allowed threshold
- the candidate retrieves a document marked for avoidance on a question where the baseline did not retrieve it, even if a different question improves

Defaults:

- recall delta must be at least `-0.01`
- faithfulness delta must be at least `-0.01`
- latency increase must be no more than `1000 ms`

Deltas are **candidate minus baseline**, not relative percentage changes. A negative quality delta means a lower score; a positive latency delta means a slower run. For recall, `-0.01` allows a drop of one percentage point, not one percent of the baseline value. The gate compares deltas rounded to four decimal places for quality and two for latency; equality with a threshold passes.

All three threshold overrides must be finite numbers. `nan`, `inf`, and `-inf` are rejected with an error naming the parameter and a nonzero exit, rather than silently disabling a gate.

Override the thresholds explicitly using the `BASELINE_REPORT` and `CANDIDATE_REPORT` variables set in Demo Commands; for example, require no quality decrease while allowing up to 500 ms more average latency:

```bash
python scripts/check_regression.py "$BASELINE_REPORT" "$CANDIDATE_REPORT" \
  --min-recall-delta 0 \
  --min-faithfulness-delta 0 \
  --max-latency-increase-ms 500
```

Both input JSON reports must contain `retrieval_recall_at_k`, `average_faithfulness_score`, and `average_latency_ms` as finite numbers. Both scores must lie between 0 and 1 inclusive. Latency must be nonnegative. Missing fields, `null`, quoted numeric strings, booleans, and nonfinite values are rejected. The diagnostic names the file and field, with `left` identifying the baseline and `right` the candidate.

The gate prints `PASS` and exits 0 when all checks pass. A regression prints `FAIL` with the affected thresholds or newly retrieved avoided documents and exits 1.

Both comparison commands exit 2 for malformed or incompatible inputs, before any verdict. For detailed reports, they match unique question IDs, exact question text and the sets of expected and avoided document IDs. They accept reordered rows and reject changed definitions, duplicate question IDs or a mix of detailed and aggregate-only inputs.

The commands recompute mean recall from ranked document IDs and require agreement with the saved value at four decimal places. They also recompute avoided hits independently of saved pass flags. Faithfulness and latency use the recorded aggregates. Review the corpus, prompts and models separately using the [evaluation protocol](docs/eval_protocol.md).

When both reports omit `per_question_results` or supply empty lists, the commands label the comparison **aggregate-only**. A pass in this mode covers just the three numeric thresholds. CI tests this legacy mode and verifies that the detailed examples fail for exactly the new CloudTrail hit.

## Tests

Run the current test suite with:

```bash
python -m pytest
```

## Roadmap

1. Add more experiment configs for chunk size and prompt variants.
2. Add a lightweight dashboard once the core CLI workflow is stable.
