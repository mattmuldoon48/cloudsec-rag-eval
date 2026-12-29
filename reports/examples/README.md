# Checked-in example reports

`reports/runs/` and `reports/summaries/` are generated locally and ignored by git. This directory contains sanitized Markdown summaries and the ranked document IDs needed to replay the retrieval comparison without OpenAI calls.

## Included artifacts

| File | Source run | What it supports |
| --- | --- | --- |
| `official_notes_2026-05-25_summary.md` | `reports/runs/run_official_notes_2026-05-25T22-25-06Z_efcf79b0-4b44-4a71-a48b-342aa8e000c3.json` | Top-3 official-source-notes metrics shown in the [V1 comparison](../../docs/evaluation.md#eval-coverage). |
| `official_notes_top5_2026-05-25_summary.md` | `reports/runs/run_official_notes_top5_2026-05-25T22-27-41Z_2590bdc2-a9d8-4a25-bd6b-7ff3cec8bbd0.json` | Top-5 official-source-notes metrics shown in the [V1 comparison](../../docs/evaluation.md#eval-coverage) and the example report shape. |

## Saved rankings

The [top-three](official_notes_2026-05-25_retrieval.json) and [top-five](official_notes_top5_2026-05-25_retrieval.json) files contain the run ID, timestamp, aggregate scores, experiment name, depth and five fields per question. Those fields are the ID, question text, expected documents, avoided documents and retrieved documents in chunk order. Repeated IDs indicate multiple chunks from one document. The files omit generated answers, judge text, raw source content and machine-specific paths.

Use these files for [retrieval replay and comparison](../../docs/evaluation.md#replay-the-comparison-offline). Use full run JSON for answer evaluation or report export. The saved aggregate faithfulness, latency and cost values come from the original runs and cannot be reconstructed from rankings alone.

## What these artifacts prove

They show that the checked-in 25-question official-source-notes eval produced the recorded recall@k, faithfulness, latency, estimated-cost, failed-retrieval, and missing-point values for those local runs.

They do not prove production readiness, general cloud-security accuracy, stable latency, or performance on upstream AWS/NIST documentation. The source corpus is small and uses concise local notes.

## Historical local reports

Older generated files may exist under ignored `reports/runs/` or `reports/summaries/` directories in a working tree. Earlier 8-question reports are historical local artifacts. Use the 25-question artifacts in this directory to reproduce V1.
