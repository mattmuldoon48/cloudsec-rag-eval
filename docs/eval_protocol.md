# Eval Protocol

This document describes the checked-in evaluation setup and the limits of what the current numbers prove.

## Document sources

The repository contains two local document sets under `data/raw_docs/`:

- **Synthetic starter docs**: short, non-official sample notes used by the original starter eval (`data/eval_sets/cloudsec_eval_v1.jsonl`). These are useful for exercising the pipeline locally, but they should not be described as AWS, NIST, or production guidance.
- **Official-source notes**: concise local notes derived from public AWS IAM, AWS CloudTrail, and NIST SP 800-61 Rev. 3 sources. These notes include source URLs in `data/doc_manifest.json`, but they are not full copies of the upstream documentation.

The README metrics use the official-source-notes question set rather than the starter question set. This does not select an official-only retrieval corpus: with the default raw-document directory and manifest, index builds include both synthetic samples and official-source notes. Experiment names, `source_type`, and `is_official` do not filter indexed or retrieved documents. Synthetic samples can therefore appear as answer evidence. To evaluate an official-only corpus, prepare a separate raw-document directory and matching manifest, then build a separate index using the README's [alternate-corpus instructions](../README.md#ingest-an-alternate-corpus); treat those results as a different corpus experiment.

## Chunking and retrieval setup

The official-source experiments use:

- Configs: `configs/official_notes.json` and `configs/official_notes_top5.json`
- Eval set: `data/eval_sets/cloudsec_official_notes_eval_v1.jsonl`
- Chunk size: `700` characters
- Chunk overlap: `100` characters
- Embedding model: `text-embedding-3-small`
- Generation model: `gpt-4.1-mini`

`official_notes` retrieves the top 3 chunks. `official_notes_top5` retrieves the top 5 chunks. The index is generated locally under `data/indexes/`, which is ignored by git.

Compare retrieval experiments only when the saved index and eval config describe the same source set, chunking settings, prompt paths, and eval set. If any of those inputs change, treat the result as a new experiment rather than attributing the delta only to top-k.

Chunking uses fixed Python string slices, not token counts, words, or Markdown sections. It strips surrounding whitespace from the input and each window, advances by `chunk_size - chunk_overlap`, and omits empty windows. Words, headings, and code fences can be split. Because window edges are stripped, configured overlap is an offset policy, not a guarantee of that many shared visible characters.

Embedding requests contain only `chunk.text`; manifest titles, source URLs, and notes are not appended to that text. Generation and faithfulness judging instead render the selected chunks with numbered title/path headers. Neither expands a hit to the whole document or neighboring chunks, nor rejoins overlapping windows. A document-level retrieval hit can therefore omit the passage needed to answer the question.

### Preview chunk text and evidence

After setup, run this from the repository root to inspect a chosen chunk without an API key, index build, model call, or output files. This previews `chunks[0]`, not a query's retrieval result; change the index to inspect other windows.

```bash
python - <<'PY'
from pathlib import Path
from cloudsec_rag.chunk import chunk_documents
from cloudsec_rag.config import load_settings
from cloudsec_rag.generate import build_evidence_section
from cloudsec_rag.ingest import load_raw_documents
from cloudsec_rag.schemas import RetrievedChunk

settings = load_settings(Path("configs/official_notes.json"))
documents = load_raw_documents(settings.raw_docs_dir, settings.doc_manifest_path)
chunks = chunk_documents(documents, settings.chunk_size, settings.chunk_overlap)
chunk = chunks[0]
print(f"{chunk.chunk_id}: {len(chunk.text)} characters")
print("Embedding input:", repr(chunk.text))
# Renderer example only: no similarity score was computed.
example = RetrievedChunk(**chunk.model_dump(), score=0.0)
print("Evidence header and text:")
print(build_evidence_section([example]))
PY
```

## Eval set design

The current official-source-notes eval set has 25 questions:

- single-source questions for IAM, CloudTrail, and NIST notes
- multi-source questions requiring evidence from more than one document
- ambiguous cloud security questions spanning prevention, detection, and response
- not-enough-information questions that should avoid unsupported specifics
- `avoided_doc_ids` cases that check whether unrelated documents were retrieved

Each JSONL row includes an `id`, `question`, `expected_doc_ids`, and `expected_answer_points`. Some rows also include `avoided_doc_ids`.

### Authoring and validating a custom eval file

Use one JSON object per nonblank line. For example:

```json
{"id": "custom_iam_1", "question": "How should IAM permissions follow least privilege?", "expected_doc_ids": ["aws_iam_official_notes"], "expected_answer_points": ["grant only needed permissions"]}
```

The file must contain at least one question. Each row requires a nonblank `id` and `question`, plus a nonempty `expected_doc_ids` list. Question IDs must be unique across the file. `expected_answer_points` and `avoided_doc_ids` default to empty lists when omitted. Every entry in all three lists must contain non-whitespace text. The expected and avoided document IDs must not overlap. IDs are not trimmed or normalized, so use exact manifest IDs without surrounding whitespace.

Only those five fields are accepted. Unknown keys, including `avoided_doc_id` or `expected_answer_point`, fail validation rather than silently dropping an intended diagnostic. Omit an optional field only when you intentionally do not want that check.

After installing the project, run this preflight from the repository root, replacing the final path with your custom file:

```bash
python -c 'import sys; from pathlib import Path; from cloudsec_rag.evaluate_retrieval import load_eval_questions; questions = load_eval_questions(Path(sys.argv[1])); print(f"Validated {len(questions)} questions")' \
  data/eval_sets/cloudsec_official_notes_eval_v1.jsonl
```

This loads and validates questions without an API key, index, or model calls. It does not check that document IDs exist in the manifest or index, or that answer points are supported by the corpus; review those separately.

To evaluate the new file, set `eval_set_path` in a copy of an experiment config, then pass that config to `python scripts/run_eval.py --config PATH`. There is no separate `--eval-set` flag. Relative paths resolve from the repository root, not the config file's directory.

## Recall@k calculation

Recall@k is calculated per question from document IDs, not chunk IDs:

```text
len(set(retrieved_doc_ids) & set(expected_doc_ids)) / len(set(expected_doc_ids))
```

Both lists are treated as sets for scoring. For example, expected IDs `["iam", "iam", "logs"]` and retrieved IDs `["iam"]` produce recall `0.5`; repeated expected IDs do not weight a document more heavily.

A question expecting one document scores `1.0` if that document appears in any retrieved chunk and `0.0` otherwise. A question expecting three documents scores `0.6667` when two of the three expected document IDs appear in the retrieved chunks. The run-level `retrieval_recall_at_k` is the average of per-question recall values.

### Replay saved rankings

The [offline commands](../README.md#replay-the-comparison-offline) compute retrieval metrics from the document IDs preserved in rank order. Each position represents one chunk. Repeated document IDs consume separate positions. Keep the first k positions before deduplicating IDs for recall. If any row has fewer than k saved positions, the replay stops rather than extrapolating.

The May 25 runs share the same first three document IDs on every question. Keeping four positions from the saved top-five rankings yields 0.9467 mean recall. Questions 18 and 19 remain incomplete. No new answers were generated or judged. A test checks both reports against the 25 question definitions and counts which queries retrieved a synthetic source using the manifest's `is_official` field. That count measures exposure to synthetic evidence, regardless of whether an answer cited it.

### Interpreting avoided-document checks

`avoided_doc_ids` identifies documents the author expects to be unrelated to a question. These checks leave recall@k unchanged. On detailed reports, the regression gate intersects each question's retrieved and avoided IDs in each run and fails for any newly retrieved avoided ID. A repeated baseline hit alone does not fail the gate. Fixing one hit cannot offset a new one on another question. The comparison command displays the same details without applying a verdict.

`avoided_doc_ids_found` lists avoided IDs that were retrieved, and `avoided_doc_ids_pass` is `true` when that list is empty. A question with `avoided_doc_ids: []` also emits `true`: it has no configured avoidance check, not a measured pass.

For an avoided-document pass rate, first select only questions with non-empty `avoided_doc_ids`. The denominator is that selected question count; the numerator is the selected questions with `avoided_doc_ids_pass: true`. If no questions configure avoided IDs, report **not assessed**, not 100% passed. The [checked-in official-notes example](../reports/examples/official_notes_top5_2026-05-25_summary.md) reports `2 / 3` avoided-document checks across 25 questions; the denominator is three, not 25.

The per-question CSV represents an empty avoided-ID list as a blank cell and the pass flag as `True` or `False`. Filter on the avoided-ID column before counting passes; do not treat either non-empty Boolean string as a truthiness test. Inspect JSON or CSV for this diagnostic; the generated Markdown summary does not include it.

### Interpreting failed retrievals

The exported **Failed retrievals** count (`failed_retrieval_count`) counts questions whose saved `recall_at_k` is below `1.0`, once per question. Finding two of three expected documents therefore counts as one failed retrieval, just as finding none does. This is an incomplete-document-coverage count, not a count of empty result sets, missing documents, or API/execution errors.

Mean recall and the failure count describe different properties: improving a question from zero recall to `2/3` raises mean recall but leaves that question in the failure count. Inspect `expected_doc_ids` and `retrieved_doc_ids` in the JSON report to identify the missing documents before changing retrieval settings. The per-question CSV joins document-ID lists with `, ` for review; use the JSON arrays for exact programmatic comparisons because an ID can itself contain that delimiter.

## Faithfulness judging

For each question, the pipeline generates an answer from retrieved evidence and sends the question, answer, and evidence to the faithfulness judge prompt in `prompts/faithfulness_judge_v1.txt`. This is an LLM-as-judge score, so it should be read as a structured review signal rather than an authoritative ground-truth label.

The judge returns structured JSON with:

- `faithfulness_score` between `0.0` and `1.0`
- `is_faithful`
- `unsupported_claims`
- `rationale`

The reported `average_faithfulness_score` is the average judge score across questions. Citation presence and citation-number validity are checked separately in code. Expected answer points are checked with lightweight keyword overlap, so missing-point counts are a heuristic review aid rather than a semantic grading system.

### Authoring and previewing prompt templates

Select custom templates through the experiment JSON fields `answer_prompt_path` and `faithfulness_judge_prompt_path`. Templates use Python `str.format`: the answer template can reference `{question}` and `{evidence}`; the judge template can also reference `{answer}`.

Double literal braces in template text, including JSON examples: `{{` and `}}` render as `{` and `}`. The bundled judge template demonstrates this. Braces inside substituted question, evidence, or answer values do not need escaping. Invalid format syntax or unknown placeholders fail before the corresponding model request, not through the judge-response fallback below.

From the repository root, preview both templates without an index, API key, or model calls; replace the filenames with your custom paths:

```bash
python - <<'PY'
from pathlib import Path

values = {
    "question": "What does this policy allow?",
    "evidence": '[1] Policy | policy.md\n{"Effect": "Allow"}',
}
templates = (
    ("prompts/answer_v1.txt", values),
    ("prompts/faithfulness_judge_v1.txt",
     {**values, "answer": "The policy allows the action [1]."}),
)
for filename, fields in templates:
    print(f"\n=== {filename} ===")
    print(Path(filename).read_text(encoding="utf-8").format(**fields))
PY
```

### Interpreting judge-output failures

Unparseable judge text or a response that fails the judgment schema becomes a conservative fallback: `faithfulness_score=0.0`, `is_faithful=false`, and `unsupported_claims=["Judge did not return valid JSON."]`. This diagnostic also covers syntactically valid JSON with missing or extra fields, wrong types, or invalid score ranges. Its `rationale` preserves the raw response with surrounding whitespace stripped; it is not an explanation of unsupported answer claims.

Fallback zeros remain in `average_faithfulness_score`, so a drop can reflect unusable judge output rather than a substantive judgment that answers are unfaithful. Inspect `per_question_results[].answer_eval.unsupported_claims` and `.rationale` in the full JSON report to distinguish these cases; compact Markdown/CSV exports omit those diagnostic fields. This fallback handles returned text, not API or network exceptions, which are outside the parser's error handler.

### Interpreting citation checks

- `has_citations` is `true` when the answer contains any bracketed numeric citation such as `[1]`, even if that number is outside the retrieved source list.
- `citation_coverage` is the fraction of distinct cited numbers within `1..len(retrieved_chunks)`, rounded to four decimal places. Repeated references to the same number count once; answers without numeric citations score `0.0`. With one retrieved chunk, `[1] [1] [2]` scores `0.5`.
- The exported Markdown **Citations** column shows only `has_citations`, so `yes` does not establish citation-number validity. Inspect `citation_coverage` in the per-question CSV or JSON `answer_eval` object as well.

These are citation-syntax diagnostics, not measures of how many claims are supported or how much of the retrieved evidence was cited. Even `citation_coverage=1.0` does not establish that the cited evidence supports the answer; review the evidence and faithfulness judgment separately.

### Interpreting expected-answer-point checks

A point counts as covered when **at least half** its distinct normalized keywords occur anywhere in the answer. Matching lowercases ASCII alphanumeric tokens, removes a fixed stopword list, and applies simple suffix stripping. Repeating a keyword does not increase coverage.

The matcher removes numeric citations before extracting answer keywords. For example, `[2] [3]` alone gives no credit for the revision numbers in `Rev. 3 supersedes Rev. 2`. Numbers written in the answer text still count. The citation checks use the original answer.

For example, the expected point `remove inactive access keys` is treated as covered by `Inactive keys remain enabled.`: `inactive` and `key` match two of four expected keywords. This is a false positive, not acceptable security guidance. `Do not remove inactive access keys.` also passes the keyword check despite negating the requested action. The matcher does not understand negation or relationships between words, and synonymous wording can still be marked missing.

An empty `missing_expected_points` list is therefore not proof of correctness or completeness. It is also empty when no expected points are configured; a point containing only removed stopwords is treated as covered even by an empty answer. Review `per_question_results[].answer_eval.missing_expected_points` alongside the answer, evidence, and independent faithfulness judgment. The keyword diagnostic does not revise the judge's score.

## Latency and cost reporting

Latency and estimated cost are included to make experiment tradeoffs visible, not to claim production performance.

- `latency_ms` measures retrieval time for a question.
- `answer_latency_ms` measures answer generation plus faithfulness judging for a question.
- `average_latency_ms` is the mean of the separately recorded phases: for `N` questions, total retrieval-plus-answer/evaluation time is divided by `2 * N`, not `N`. For example, `100 ms` retrieval and `900 ms` answer/evaluation yield a phase average of `500 ms`, not the combined `1000 ms`. It is not end-to-end question latency, p95 latency, or a production service SLO.
- `estimated_cost_usd` is calculated from approximate token assumptions in `src/cloudsec_rag/metrics.py`; it is not provider billing data.

For combined measured time per question, add its `latency_ms` and `answer_latency_ms` in the JSON report or exported CSV. This includes faithfulness judging, not just answer generation; index loading, eval-set loading, and report writing are outside the recorded phases. Before rounding, the reported phase average is half the mean combined measured time per question; independently rounded saved timings can produce small reconstruction differences.

### Cost estimator scope

The evaluator in `src/cloudsec_rag/evaluate_retrieval.py` uses the number of eval questions as `N`. For each question, it adds the character counts of the question, generated answer, and retrieved chunk texts, then integer-divides that sum by four. The sum of those per-question estimates is `T`. The saved cost is:

```text
estimated_cost_usd = round(N * 0.0004 / 1000 + T * 0.002 / 1000, 6)
```

The embedding term uses question count, not embedding input tokens. Both rates are hard-coded in `metrics.py` and do not change with the configured embedding or generation model; generation input and output also share one rate. The calculation does not use provider-reported token usage.

Unlike the measured answer latency, this estimate does not separately account for the faithfulness-judge request or response. It also omits index-build embeddings and answer-prompt overhead such as template instructions and source headers.

Use the value only as a rough context-size tradeoff signal, not a total evaluation budget or a model-price comparison. Use provider usage and billing records to measure actual spend.

## Limitations of the 25-question eval

The current eval is a small local sanity check, not a broad benchmark:

- only three official-source note documents are represented
- the official-source notes are concise summaries, not full upstream docs
- the 25 questions were written for this repository and are not an external benchmark
- faithfulness is model-judged and can miss or overstate issues
- expected-answer-point matching is keyword based
- only three questions configure avoided documents, so the gate has limited coverage and does not measure overall precision
- latency and estimated cost are local run observations, not stable performance claims or billing records
- higher top-k can improve recall while increasing prompt context and estimated cost

The checked-in example reports prove only that those specific local runs produced the recorded metrics with the checked-in config and eval set.

## Report review checklist

When reviewing a run, check recall misses before prompt wording: a faithful answer cannot cite evidence that retrieval failed to return. Then inspect unsupported claims, missing expected answer points, avoided-doc hits, and the estimated-cost delta for the selected top-k setting.

## Expanding the eval set

To expand coverage without weakening credibility:

1. Add or update source notes in `data/raw_docs/`.
2. Add matching metadata in `data/doc_manifest.json`, including `source_type`, `source_url`, and `is_official`.
3. Add eval rows to a new versioned JSONL file under `data/eval_sets/` rather than overwriting historical results.
4. Include a mix of single-source, multi-source, ambiguous, not-enough-information, and avoided-document questions.
5. Keep `expected_doc_ids` tied to document IDs from the manifest.
6. Use `expected_answer_points` for important answer content, but manually review misses because the checker is heuristic.
7. Run the baseline and candidate configs, export reports, and commit only sanitized examples that are supported by the generated local artifacts.
