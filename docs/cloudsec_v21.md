# CloudSecRAG V2.1 · What should we put in the context window?

On 60 synthetic support tickets, hybrid search retrieved every required note for **52 tickets at depth five**. The tuned neural reranker led at depth three with **44 complete tickets**. At depth five, only one ticket separated the two. I would use hybrid search as the starting point for a five-note context and test the reranker when the context budget is smaller.

## Results

Each entry in the first four numeric columns counts questions for which the first three or five results contain **every** required note. Mean recall averages the fraction of required notes found per ticket. A question that needs three notes and retrieves two contributes 2/3 to mean recall and zero to the complete count.

| Method | Dev @3 / 1,000 | Dev @5 / 1,000 | Tickets @3 / 60 | Tickets @5 / 60 | Ticket recall @5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 666 | 799 | 33 | 46 | 89.72% |
| Word TF-IDF | 648 | 793 | 29 | 42 | 86.67% |
| Character TF-IDF | 669 | 810 | 34 | 45 | 88.89% |
| Reciprocal rank fusion | 696 | 832 | 38 | 48 | 91.94% |
| MiniLM cosine | 710 | 843 | 25 | 41 | 86.94% |
| Hybrid | 798 | 910 | 42 | **52** | **94.17%** |
| Logistic regression | 708 | 850 | 34 | 47 | 91.11% |
| Initial neural reranker | 791 | 919 | 40 | 48 | 91.94% |
| Tuned neural reranker | **809** | **922** | **44** | 51 | **94.17%** |

Hybrid search recovered seven tickets that rank fusion missed at depth five and lost three that rank fusion covered. Comparing the tuned network with hybrid search, each succeeded on 49 of the same tickets. Only the network succeeded on two, only hybrid succeeded on three, and both missed six. The small sample and the reuse of the V2 tickets make the exact order uncertain.

A complete result can still contain distractions. In an exploratory search about unauthorized AWS activity and resource changes, Google Cloud audit logs ranked second. The benchmark allows cross-cloud questions and measures coverage without a provider filter. A future evaluation should measure irrelevant context on single-cloud questions and test on newly collected tickets.

## Reproduce the comparison

Use the repository root and Python 3.12. The archive includes a vector cache and the measured run in `reports/runs/v21`. Its [reviewed dashboard](../reports/runs/v21/reviewed.html) opens in a browser without a server. In a source-only checkout, run the encoder setup below before the first benchmark.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-v21.txt -e . 'pytest>=8.4,<9'
python -m pytest -q
```

On Windows PowerShell activate the environment with `.venv\Scripts\Activate.ps1`. Installation needs package access unless dependencies are cached. With the supplied vectors, these commands refit the models and replay the reviews offline in a separate directory.

```bash
python scripts/benchmark_v21.py --out reports/runs/replay
python scripts/audit_v21.py --out reports/runs/replay
python scripts/replay_v21_reviews.py --out reports/runs/replay
```

Open `reports/runs/replay/reviewed.html`. Choose Challenge, select a method and depth, then filter for gains or losses against rank fusion. The answer review filter returns the tuned network's top-five results. Expand a ticket to inspect its retrieved notes, missing evidence, citations and grade. The dashboard also reports normalized discounted cumulative gain, which rewards relevant notes nearer the top.

The replay does not measure time. To display the original CPU measurements in the replay, append `--timings reports/runs/v21/timings.json` to the review command. The timing file is in the archive. Reproducing the same ranked IDs is necessary to reuse the saved answer reviews. Changes to numeric libraries, hardware or the training data can affect borderline rankings.

### Encode new text or measure latency

Install the optional CPU runtime and use npm to obtain the pinned model data. On a machine without npm, supply an existing package with `python scripts/setup_v21_model.py --archive /path/to/package.tgz`.

```bash
python -m pip install -c constraints-v21.txt -r requirements-v21.txt
python scripts/setup_v21_model.py
python scripts/benchmark_v21.py --out reports/runs/live --time
python scripts/audit_v21.py --out reports/runs/live
python scripts/replay_v21_reviews.py --out reports/runs/live --timings reports/runs/live/timings.json
python scripts/benchmark_v21.py --out reports/runs/live --ask "How do I review a regional change in CloudTrail?"
```

The setup script uses `npm pack --ignore-scripts` for [@xcidos/genesis-memory-model](https://www.npmjs.com/package/@xcidos/genesis-memory-model) version `0.1.0-alpha.1`. It copies only the ONNX weights and tokenizer after checking both SHA-256 digests in [semantic.py](../src/cloudsec_rag/v2/semantic.py). The encoder is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The full weights are excluded from the archive. New queries and uncached inputs need the weights. When changing the input text, supply a new `--cache PATH` to the benchmark and audit. Both accept `--data PATH` for another dataset.

The measured run used Linux, CPython 3.12.16, the [pinned numerical libraries](../constraints-v21.txt) and the [optional encoder packages](../requirements-v21.txt). After one warmup query, the tuned pipeline took **23.01 ms median and 30.03 ms p95** across 60 serial searches. This covers tokenization, query encoding, lexical scoring, candidate fusion, neural reranking and extracting one cited sentence from each of the first three notes. The process used two ONNX intra-op threads and one BLAS thread. All 60 top-five lists matched batch inference.

Startup, document encoding, model training, AI answer writing and grading are excluded from those times. The measured search ran with networking blocked and made zero paid API calls. Compute and assistant credit usage were not metered. The `--ask` command returns ranked IDs and extracts. The separate answer experiment below evaluates AI-written prose.

## Data and training boundaries

The corpus retains the original [102 notes](../data/v2/sources), with 30 per cloud provider and 12 from NIST. All are short summaries linked to publications. Evidence spans are verbatim substrings of the local notes. A span match alone does not establish that a summary covers the current vendor documentation.

The [300 original questions](../data/v2/cases) and [700 additions](../data/v2/expansion) cover 814 distinct sets of required notes. There are 264 single-source, 402 two-source and 334 three-source questions. The new questions are AI-authored, with separate AI review of their references and answers. The [60 unchanged V2 tickets](../data/v2/challenge) include 20 per cloud provider, half requiring two notes and half requiring three. These are synthetic examples. No human review or production traffic is represented.

For the supervised development results, five folds keep identical sets of required notes together. Each fold has its own training pairs, scaler and fitted model. Related prompts and individual notes can occur in different folds. The final model for the tickets uses a stricter split. The pipeline makes three passes over the 1,000 development questions.

1. Drop 58 with exactly the same required notes as a ticket.
2. Drop 279 more sharing at least two required notes with a ticket.
3. Drop two more with a character 3–5 gram TF-IDF cosine score of at least 0.50 against a ticket.

This leaves 661 training questions. Ticket labels determine exclusions and evaluation only. The rankers use question and note text, with no reference answers or labels as features. Tickets share the corpus and have been evaluated before. This is a repeatable comparison on a known benchmark.

Each training question supplies 16 distinct question–note pairs. The export contains **1,166 listed positives**, **3,966 randomly sampled unlisted notes** from outside the hybrid top 20 and **5,444 high-scoring unlisted notes** inside that shortlist. The total is **10,576 weakly labeled pairs**. An unlisted note may still be useful. The audit reconstructs shortlists, checks provenance, uniqueness and labels, and recalculates aggregate scores from individual rankings.

## How scoring works

- Rank fusion sums reciprocal ranks for BM25, word TF-IDF and character TF-IDF with a constant of 60. Zero scores receive no vote. Logistic regression combines those three raw scores with title similarity.
- The frozen encoder embeds questions, notes with their titles, and individual sentences. It truncates at 256 tokens, averages token states over the attention mask and normalizes each 384-dimensional vector to unit length.
- Hybrid search rescales each score type to the range from zero to one within a query. It gives half of the weight to note cosine similarity and half to the mean of the three lexical scores.
- The neural reranker scores the first 20 hybrid results using 11 features. They include six raw scores from the four lexical features, note cosine and maximum sentence cosine, plus query-relative versions of all except title similarity. Two hidden layers of 24 and 8 ReLU units feed a binary relevance score.
- The scaler is fitted on listed positives and random unlisted notes. With seed 410, the network trains for six epochs on this subset and continues for nine epochs on positives and high-scoring unlisted notes. Only the small ranking network is fine-tuned. The added training time and change in negative examples both contribute to the comparison.

## Answer review

Separate agents received only the question, ticket ID and five notes retrieved by the tuned network. They answered with citations and flagged missing information. Other AI agents graded the responses against the questions, reference answers and cited text. They checked whether all requested details were covered and whether the citations supported the claims. The [saved records](../data/v2/reviews/answers.jsonl) include reasons and a digest binding each grade to its ticket, reference and ordered context. The replay checks the digests and citations and reuses the recorded judgments.

**50 of 60 answers were graded fully correct and 10 partial.** Graders found support for the claims in all 60 responses. Nine partial responses lacked a required note. The tenth, `challenge_gcp_004`, had all listed notes. The notes describe a billing email alert without explaining delivery to the project owner. The response identified that gap and retained a partial grade. More retrieval alone cannot resolve a missing detail in the reference material.

This review covers one retrieval method at one depth. Shared AI biases and incomplete references can influence the scores. The comparison does not establish answer accuracy for hybrid search or a deployed assistant.

## Run files

| File under `reports/runs/v21/` | Contents |
| --- | --- |
| `report.json`, `challenge.json` | Per-question rankings and metrics for both datasets |
| `report.html`, `reviewed.html`, `reviewed.json` | Retrieval dashboard and review-enriched outputs |
| `training_pairs.jsonl` | Question ID, note ID, reference membership and sampling source |
| `corpus.npz`, `ranker.npz` | Precomputed corpus embeddings and tuned weights for live search |
| `packets.jsonl` | Inputs sent to the answer writers, with references withheld |
| `extracts.jsonl`, `timings.json` | Live extracts and per-query timings generated by `--time` |
