# CloudSecRAG V2.2 · Does a bigger index make answers better?

The clearest result came from repeating the same search task. On the original 60 support tickets, hybrid retrieval found all required notes for **52 tickets with 102 notes in the index** and **43 tickets with 555 notes**. The frozen neural reranker went from 51 to 44. Adding more relevant material can make it harder to keep every necessary fact in a short context.

A separate test uses 60 new questions written after the model was trained. Hybrid, MiniLM alone and the frozen reranker each found the full evidence for 52 of them. These questions cover different topics and have different wording. The two 52/60 results for hybrid search come from different tests.

## Run the experiment

The downloadable archive includes a browser dashboard at `reports/runs/v22/report.html`. Open it directly, choose **Answers** for the grading breakdown or **Ticket explorer** to compare the notes and responses. The **Review these tickets** link shows the original cases lost after expansion. No server, model credentials or network connection are required for the dashboard.

Use Python 3.12 in the repository root. The measured run used Linux and CPython 3.12.16. The constraints pin the numerical libraries used to rank the notes. On Windows use `.venv\Scripts\Activate.ps1` to activate the environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-v21.txt -e . 'pytest>=8.4,<9'
python -m pytest -q
```

### Replay from the supplied cache

Both the archive and a source checkout include the [frozen neural weights](../data/v22/frozen-v21.npz). The two embedding caches are included in the archive only. From a source checkout, complete the encoder setup in the next section first. With the caches present, these steps require no network or model credentials. Using a new output directory preserves the published run.

```bash
python scripts/benchmark_v22.py --out reports/runs/replay22
python scripts/depth_v22.py --out reports/runs/replay22
python scripts/replay_v22.py --out reports/runs/replay22
```

Open `reports/runs/replay22/report.html`. The first command recomputes rankings. The second checks the same top five for every hybrid and neural result before extending the search to 20. The third validates the stored responses, review inputs and individual grades and rebuilds the dashboard. It reuses the recorded votes and generation times. A different retrieval context invalidates the corresponding answer review.

### Encode notes or ask a new question

```bash
python -m pip install -c constraints-v21.txt -r requirements-v21.txt
python scripts/setup_v21_model.py
python scripts/benchmark_v22.py --out reports/runs/local22
python scripts/search_v22.py "How do I restrict anonymous access to Azure blobs?" --k 3
python scripts/search_v22.py "How can I confirm backups are retained?" --method tuned --k 5 --json
```

The [encoder setup](cloudsec_v21.md) obtains a checksum-pinned MiniLM model via npm. For offline setup it accepts a local archive. The search command uses only the note and sentence vectors from the expanded cache, embeds the new question, and returns ranked excerpts and original documentation links. The default is five hybrid results. Use `--k` from 1 to 20. To re-encode from scratch choose a new `--cache DIRECTORY` for the benchmark, depth and search commands.

## Corpus and separation

| Source family | Previous | Added | Total |
| --- | ---: | ---: | ---: |
| AWS | 30 | 177 | 207 |
| Microsoft Azure | 30 | 134 | 164 |
| Google Cloud | 30 | 142 | 172 |
| NIST | 12 | 0 | 12 |
| **All** | **102** | **453** | **555** |

Parallel agents opened the linked vendor documentation and wrote short summaries. Every note has a distinct documentation page. The added AWS material focuses on AWS Config managed rules. The additions for Azure and Google Cloud cover a broader mix of services. This uneven coverage makes it risky to compare providers directly. Notes are snapshots of the authors’ interpretations. Review current vendor documentation before relying on them.

The [protocol](../data/v22/protocol.json) fixes the model checksum, search methods, main cutoff and local generation settings. The previous model learned from 661 development questions and 10,576 weakly labeled question–note pairs. No V2.2 ticket or new note was used to train the reranker. MiniLM remains frozen. Lexical document frequencies are recomputed on each corpus, so adding notes can change the order of older notes as well as introduce new competitors.

The [new tickets](../data/v22/tickets) comprise 20 per cloud provider, evenly divided between two and three required notes. Their 150 required notes are distinct and all come from the new material. A separate agent checked the reference answers before scoring. Evidence excerpts match the local summaries exactly. The largest character 3–5 gram TF-IDF cosine similarity between a new question and any of the 1,060 previous prompts was 0.40221, below the pre-run 0.50 exclusion threshold. That check cannot rule out every semantic overlap.

The [split fingerprints](../data/v22/splits.json) freeze all questions, references and notes. The original split has been evaluated before. The new split was unseen by the fitted ranker at evaluation time, but is public with this release. All tickets are synthetic. The writers could read the notes when creating them, which can make retrieval easier. No real customer records or human grading were used.

## Retrieval results

The primary metric counts questions where the top five note IDs cover the complete reference set. Mean recall first measures the fraction of required notes retrieved for each question and then averages those fractions. The tables count tickets, each out of 60.

| Method | Original @3, 102 | Original @5, 102 | Original @3, 555 | Original @5, 555 | New @3, 555 | New @5, 555 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 33 | 46 | 22 | 31 | 41 | 47 |
| Lexical rank fusion | 38 | 48 | 18 | 36 | 43 | 48 |
| MiniLM | 25 | 41 | 16 | 28 | 40 | 52 |
| Hybrid | 42 | 52 | 28 | 43 | 48 | 52 |
| Frozen neural reranker | 44 | 51 | 28 | 44 | 46 | 52 |

The [V2.1 method description](cloudsec_v21.md) defines the five rankers. Hybrid search combines normalized lexical scores with note cosine similarity. The neural network reorders the first 20 hybrid candidates. Both use the same 384-dimensional encoder. All 300 original five-note lists across the five methods matched the earlier run exactly.

A strict ID comparison can miss substitutes. In the original cohort, hybrid lost nine tickets and gained none. The neural reranker lost seven and gained none. A separate AI reviewer read all 16 lost method–ticket pairs against the reference. In none of these cases did the remaining notes fully replace the missing facts. These are overlapping sets of tickets. The [review reasons](../data/v22/reviews/substitutions.jsonl) are available for inspection. They do not change the ID-based scores.

### Exploratory depth comparison

This analysis followed the five-note run. It measures retrieval and context size only. The word counts include titles and bodies and exclude the question, instructions, markup and answer. They are not token counts or prices.

| Hybrid depth | Original tickets on 555 notes | Mean words | New tickets on 555 notes | Mean words |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 28/60 | 161 | 48/60 | 117 |
| 5 | 43/60 | 261 | 52/60 | 198 |
| 8 | 47/60 | 402 | 57/60 | 328 |
| 10 | 51/60 | 497 | 59/60 | 410 |
| 15 | 54/60 | 725 | 60/60 | 619 |
| 20 | 56/60 | 944 | 60/60 | 830 |

Ten notes is a useful next setting to test with actual answer generation. Four original tickets still missed required notes at depth 20. Reranking those same 20 cannot recover an absent note. Those cases call for a change in candidate selection.

## Answer quality

Each local model received the same five hybrid notes in rank order and the same question. The writer saw no reference or evaluation label. Generation used each model’s chat formatting, greedy decoding, a 2,048-token context window and a maximum of 160 output tokens. The Qwen template disabled extended reasoning. Both models were asked to stay under 80 words, reference note numbers and state when the notes lacked a requested detail.

The prespecified comparison was between Qwen3 0.6B Q4_K_M and TinyLlama Chat 1.1B IQ2_XXS. After testing the runtime on one original ticket, I also added an exploratory assistant comparison. Separate assistant agents each processed 20 tickets with the same instructions and five-note inputs. They received the 80-word limit in text and ran outside the local inference harness. Their latency, token budget and runtime differ. This comparison is descriptive.

| System | Fully correct | Claims supported | Both | Both and all required citations | Same grade |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 4/60 | 19/60 | 4/60 | 4/60 | 56/60 |
| TinyLlama Chat 1.1B | 0/60 | 5/60 | 0/60 | 0/60 | 58/60 |
| Assistant agents (exploratory) | 53/60 | 60/60 | 53/60 | 52/60 | 60/60 |

Two independent AI reviewers graded each response in batches of ten questions. They saw the question, the reference, the retrieved notes and anonymously labeled candidates in independently shuffled order. Style can still reveal which system wrote an answer. The [rubric](../data/v22/rubric.md) distinguishes full correctness, partial answers, incorrect answers and abstentions. Each reviewer also checked whether all substantive claims followed from the supplied notes. Agreement requires the same grade, independent of the support flag. Reviewers and assistant writers may share biases.

The strict measure requires both reviewers to mark an answer fully correct and every claim supported. A separate citation check parses individual bracketed integers like `[2]`, maps them back to ranked notes and checks that all required notes were named. This cannot prove that a cited paragraph supports the adjoining sentence.

The fresh split illustrates a limitation of matching exact IDs. On `fresh_gcp_002`, the search missed the designated note on tags but retrieved an older organization policy note that explained the relevant condition. Both reviewers accepted the assistant response. The automated ID check still marked that retrieval incomplete. Inspecting these two results together is more informative than counting either alone.

Qwen3 named every required note in 38 responses. Only 4 passed the strict answer test. For example, in `fresh_aws_001`, the notes described an age limit and a separate restriction on root credentials. The model cited both notes while reaching the wrong conclusion about both keys. Returning the right evidence is necessary for answering many tickets but does not guarantee that a model uses it correctly.

| Local model | Median seconds | 95th percentile seconds | Hit 160-token limit | Total generated tokens |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 6.04 | 10.18 | 2/60 | 4,204 |
| TinyLlama 1.1B | 14.05 | 18.78 | 59/60 | 9,490 |

The two CPU processes overlapped on the same host with four threads each. Prompt processing and decoding were timed together. Model loading, retrieval, the additional assistant responses and grading are excluded. The token limit and repeated text in the TinyLlama responses make these results specific to this prompt, quantization, runtime and decoding configuration. They should not be generalized to larger models. Neither run used a paid model API. This does not measure subscription credits, compute costs or electricity.

The strongest follow-up is to compare a stronger local instruction model at five and ten notes on a newly collected set, with human adjudication before changing the default. In this release, live search returns the underlying sources for review.

## Generate new answers

Replaying the measured run needs none of the following downloads. For fresh local generation, install the optional CPU runtime. Building the Python binding from source can require a C++ compiler and CMake. The model setup uses npm with lifecycle scripts disabled and reads only the named data parts, verifying the complete GGUF files against [pinned SHA-256 checksums](../src/cloudsec_rag/v22/generate.py). The full weights are excluded from the distribution.

```bash
python -m pip install -c constraints-v21.txt -r requirements-v22.txt
python scripts/setup_v22_models.py
python scripts/benchmark_v22.py --out reports/runs/new22
python scripts/depth_v22.py --out reports/runs/new22
python scripts/benchmark_v22.py --out reports/runs/new22 --generate qwen
python scripts/benchmark_v22.py --out reports/runs/new22 --generate tinyllama
```

Weights came from the [TriPilot Qwen package](https://www.npmjs.com/package/tripilot-model-qwen) and [Slaunt TinyLlama data packages](https://www.npmjs.com/package/slaunt-model-tinyllama-1b-part1). Model information is available for [Qwen3](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) and [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0). Use `--archives DIRECTORY` with the original npm tarballs to assemble the weights offline. The local runner reuses an existing matching response file to resume interrupted work. Choose a new output directory for an independent run. CPU libraries and hardware can affect exact outputs and timings.

### Blind review on a new run

```bash
python scripts/review_v22.py export --out reports/runs/new22 --blind reports/runs/blind22
```

This exports twelve files, `1a.jsonl` through `6b.jsonl`, and the rubric. With no new assistant responses provided, the comparison reuses the saved assistant responses for matching packets. Keep each reviewer separate from the other reviewer’s votes. Each file needs one vote for each of 30 candidate tags. Save a corresponding file named `votes1a.jsonl`, and so on. The required fields are `tag`, `grade`, `supported` as a JSON boolean, and `reason`. After collecting both sets of votes, run the import and dashboard commands.

```bash
python scripts/review_v22.py import --out reports/runs/new22 --blind reports/runs/blind22 --records reports/runs/records22
python scripts/replay_v22.py --out reports/runs/new22 --records reports/runs/records22
```

Import checks the blinded input order, candidate identities, and the response and reference digests. The replay uses the specified records. The original grade files remain available as a separate frozen experiment.
