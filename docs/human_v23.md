# Human review of reference answers

The blank review form contains 12 synthetic tickets and 30 local source summaries. A reviewer checks whether the proposed answer is accurate and whether the cited material supports it. Coverage benchmarks use exact note IDs, so a reviewer can also flag a plausible alternative reference. This exercise reviews the reference data. It does not grade model outputs or establish human agreement with the previous AI judges.

## Review a ticket

Open `reports/runs/v23/review.html` in a browser with JavaScript enabled. The packaged queue starts with zero decisions. Ticket text, local evidence and proposed answers are embedded. Following the publication links requires internet access.

1. Read the question and proposed answer. Compare each highlighted excerpt with the corresponding vendor publication. A highlight marks text from a local summary.
2. Tick each source you personally checked. Choose a decision and record a specific reason. The form requires all source checks for approval or revision.
3. Select **Save & continue**. **Previous** and **Next** move between items without recording a decision. Edits reopen a saved decision as a draft.
4. Select **Export JSON**, enter a name or alias and personally attest to the saved decisions. Partial exports include only saved decisions. A JSON file contains the reviewer alias and comments, so avoid sensitive details and keep it private.

| Decision | Included in the verified subset |
| --- | --- |
| Approve | Original answer and original evidence |
| Revise answer | Reviewer’s new answer with the same evidence |
| Flag for review | No. Use this for missing sources, incomplete support or ambiguous questions. |
| Exclude | No. Use this for a ticket unsuitable for evaluation. |

Progress is stored locally when the browser allows it. Keep the same file, location and browser profile while reviewing. If storage is blocked, export before closing the page. Use separate browser profiles for separate reviewers. A downloaded JSON file is an audit record for the importer. The form does not load prior downloads.

## Validate a download

Use the project root and Python environment from the V2.2 experiment. Replace the download path with the actual exported filename. Choose a new output directory for each revision.

```bash
python scripts/human_v23.py import --decisions /path/to/download.json --out reports/runs/v23/reviewer01
```

The importer checks the frozen dataset and retrieval order, queue fingerprint, reviewer declaration and timestamp, unique ticket IDs, decisions, comments, revised answers and source checks. It rejects empty submissions. The source checkboxes and identity are self-attested. The importer cannot authenticate a person, inspect browsing history or independently verify their judgment.

The new directory contains three files.

- `decisions.json` preserves the submitted decisions and provenance.
- `summary.json` records the receipt digest, review counts and outstanding ticket IDs. A flag or exclusion counts as reviewed but never as verified.
- `verified.jsonl` contains only approved and revised tickets using the original question and evidence schema. It can be empty if all submitted decisions were flags or exclusions.

The process leaves the original V2.2 references, splits and earlier scores unchanged. Keep each reviewer’s subset isolated and reconcile conflicting revisions before any future evaluation. Report the actual verified count and identify this small targeted subset separately from the main benchmark.

## Rebuild the queue

```bash
python scripts/human_v23.py export
```

This uses `data/` and `reports/runs/v22/retrieval.json`. Both commands accept `--data` and `--retrieval` to override these inputs. Export accepts `--html` for a different file path. A source-only checkout needs a [V2.2 retrieval run](cloudsec_v22.md) first.

The queue samples the fresh V2.2 split deterministically. For each provider and each required count of two or three notes, it takes the first complete ticket and first miss by ID under hybrid retrieval at depth five. Where a group has one outcome, it takes the first two tickets. The resulting sample has four tickets per provider and six at each source count. Nine searches were complete and three missed a source. The form hides the retrieval outcome to limit anchoring. This small targeted review cannot estimate accuracy across the corpus.
