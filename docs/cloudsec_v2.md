# CloudSecRAG V2 · Multi-source retrieval

How often does a search return **every note needed to answer a question**? On 60 new synthetic support tickets, rank fusion retrieved the full set for 38 tickets at depth three and 48 at depth five. The remaining 12 tickets illustrate why average recall alone can give a misleading impression of completeness.

## Reproduce the experiment

Use Python 3.11 or newer in the repository root. The existing project dependencies support V2. The benchmark makes no network or model calls. Installation requires access to the Python package index unless the wheels are already available.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e . 'pytest>=8.4,<9'
python scripts/benchmark_v2.py --challenge
python -m pytest -q
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. The existing Poetry workflow also works. Run `poetry run python scripts/benchmark_v2.py --challenge` after installing the dependencies.

Open `reports/runs/v2/report.html` locally. Choose **Challenge** to see just the tickets. Select a method or filter by number of required notes, then expand any question to compare the ranked results with the expected evidence. Every title links to the original publication. The report is self-contained and requires JavaScript.

| Option | Effect |
| --- | --- |
| `--validate-only --challenge` | Check both datasets and their separation without fitting a ranker or writing reports. |
| `--k 1 3 5 10` | Evaluate multiple depths on a single ranking per method. |
| `--lexical-only` | Run the four unsupervised methods. |
| `--out PATH` | Select a report directory. Use a new directory to preserve prior results. |
| `--data PATH` | Load another root containing `sources/`, `cases/` and optionally `challenge/`. |
| `--export-v1 NEW_DIR` | Create source notes, a manifest and a development question file compatible with the original pipeline. |

## Results from the first snapshot

Each row uses the same 102 source notes. A complete result contains all required notes. Percentages in the recall columns are averages of the per-question fractions of required notes found.

| Method | Development complete @3 | Development complete @5 | Recall @5 | Challenge complete @3 | Challenge complete @5 | Recall @5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 219/300 | 260/300 | 94.67% | 33/60 | 46/60 | 89.72% |
| Word TF-IDF | 216/300 | 256/300 | 94.17% | 29/60 | 42/60 | 86.67% |
| Character TF-IDF | 224/300 | 259/300 | 94.56% | 34/60 | 45/60 | 88.89% |
| Reciprocal rank fusion | 224/300 | **270/300** | **96.22%** | **38/60** | **48/60** | **91.94%** |
| Logistic regression | **232/300** | 267/300 | 95.89% | 35/60 | **48/60** | 91.39% |

At depth five, fusion completed 13 development questions that BM25 missed and lost three that BM25 had completed. The aggregate gain of ten hides those three regressions. Compare the per-question lists in the interactive report to review individual failures.

| Required notes | Development complete @5, fusion | Challenge complete @5, fusion |
| --- | ---: | ---: |
| One | 102/102 | No such cases |
| Two | 103/109 | 27/30 |
| Three | 65/89 | 21/30 |

The challenge contains only multi-source questions. Its mix is harder by design. A difference of two tickets between methods provides limited evidence for generalizing to live support traffic.

### Worked failure

In `aws_019`, a reviewer asks how to distinguish an S3 policy allowing outside access from evidence of actual object reads. Fusion at depth five found the IAM Access Analyzer note but missed the CloudTrail data-events note. That question earns half credit for recall and zero for completeness. The answer requires both pieces.

## Data and review

- [Source notes](../data/v2/sources) contain 30 original summaries for each of AWS, Microsoft Azure and Google Cloud, plus 12 NIST publication summaries. Each record includes an official page URL. Notes are short paraphrases of the cited material and can age as services change.
- [Development](../data/v2/cases) contains 86 AWS, 80 Azure, 80 Google Cloud, 26 NIST and 28 mixed questions. The 300 cases have 587 supporting excerpts.
- [Challenge](../data/v2/challenge) contains 20 synthetic support tickets per cloud. Agents wrote them from the notes without access to the development questions or scores. Each cloud has ten two-note and ten three-note tickets, totaling 150 supporting excerpts.
- A second agent reviewed each batch for ambiguity, source necessity and evidence alignment. There has been no independent human adjudication. Real support requests may be more ambiguous. These datasets are published research examples, unsuitable for claims of production answer quality.
- A source row has `id`, `title`, `url` and `text`. A case has `id`, `question`, `answer` and `evidence`, a mapping from required note IDs to exact substrings of those notes. Evidence spans come from local summaries. The original linked documents may use different wording.
- The loader rejects duplicate JSON keys, missing or extra fields, blank text, duplicate IDs, repeated page paths, duplicate normalized notes or questions, unexpected URL hosts, dangling IDs and invalid evidence. Matching substrings establish provenance. They cannot establish semantic correctness or completeness.

## Methods and limitations

Rank complete notes by title and body. Fitting text vectorizers uses the note corpus. Only question text enters query features. Reference answers, excerpt text and document IDs are excluded from feature construction. Equal scores use ascending note ID as a deterministic tie-breaker. Zero-match results may fill unused slots.

| Method | Scoring |
| --- | --- |
| BM25 | Unique query terms with English stop words removed, positive IDF, k1 = 1.2, b = 0.75. |
| Word TF-IDF | Word unigrams and bigrams, English stop words removed, sublinear term frequency and cosine similarity. |
| Character TF-IDF | Word-boundary character 3–5 grams with sublinear term frequency and cosine similarity. |
| Rank fusion | Sum 1 / (60 + rank) for positive matches in the three lexical methods. Ties receive an equal rank. |
| Learned ranker | Standardized BM25, word, character and title-only TF-IDF scores. Class-balanced logistic regression predicts whether a note is listed in the evidence. |

**Development evaluation.** Five-fold group cross-validation assigns every question with the same set of required IDs to the same fold. Each prediction comes from a model fitted on the other four folds, including fitting the scaler there. The 300 questions have 299 distinct evidence sets. Individual source notes and topics still occur across folds. Unlisted documents are treated as negative examples for this baseline only. Some can be relevant.

**Separate challenge.** The command rejects repeated normalized question text or IDs between splits. It removes development questions with an identical required-source combination to any challenge question before fitting one model on the remaining 270 development cases. No ticket labels enter model fitting. Both splits use the same notes. This measures new question wording and combinations over a familiar corpus. Once used for tuning, the challenge needs a fresh successor.

**Metrics.** Mean recall gives a question with two of three required sources a score of 2/3. Complete coverage requires all three. Binary nDCG discounts each relevant hit by its rank and divides by the best possible gain at that depth. A query can have perfect nDCG but incomplete coverage when the cutoff is smaller than the number of required sources.

**Comparability.** V1 searched chunks of six mixed notes using embeddings on 25 questions. V2 ranks different documents on a different question set. The percentages cannot be interpreted as a before-and-after change. V2 reports retrieval only. No answer model, semantic embedding model or LLM judge ran for these results. No production timing, cost or faithfulness measurements are implied.

## Files and next experiments

The command writes `report.json`, optional `challenge.json` and a standalone `report.html`. JSON reports contain ranked IDs, group metrics, source notes, references, library versions and content fingerprints. The first run used Python 3.12.16, scikit-learn 1.10.0 and NumPy 1.26.4. Its SHA-256 dataset fingerprints begin with `5b648170a9b2` for development and `af192ae09ef7` for the challenge. Library versions can change the details of cross-validation or score ties.

A separate `review-*-k5.jsonl` contains 951 development question–note pairs that BM25 scored above zero in its top five and that were absent from the reference set. Labels start at `null`. Reviewers should decide whether each candidate supplies useful answer evidence before treating it as a negative for training. Rerunning at the same maximum depth and dataset fingerprint preserves the queue. No challenge questions enter it.

To compare the original vector pipeline on the same development notes, use `--export-v1 data/processed/v2-inputs` with a new path. The outputs are `raw_docs/`, `doc_manifest.json` and `eval.jsonl`. Set the corresponding paths and **separate** processed and index directories before any live run. Follow the [original pipeline instructions](evaluation.md#data-sent-to-openai) for API billing and data handling. The export alone makes no API calls.

The next experiment is to review the missing-source cases, add independently labeled queries with insufficient evidence, and compare lexical retrieval against semantic and hybrid search on a fresh test sample. Keep the current snapshot frozen to retain a reproducible reference.
