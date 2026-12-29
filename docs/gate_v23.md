# V2.3 regression gate

Compare two saved runs on identical tickets. The gate works offline and ignores saved summary statistics. Replace the filenames below with your baseline and candidate runs.

```bash
python scripts/gate_v23.py baseline.json candidate.json --json
```

A run is a JSON object with a corpus fingerprint, method name and one row per ticket. The optional split label must match across runs. This example illustrates the format with a single synthetic observation.

```json
{
  "schema": "cloudsec-run/v2.3",
  "method": "example",
  "corpus": "example-corpus-fingerprint",
  "split": "example",
  "rows": [
    {
      "id": "ticket_01",
      "question": "Which two notes support this decision?",
      "required": ["a", "b"],
      "ranked": ["a", "b", "c"],
      "words": 130,
      "answer_correct": true,
      "latency_ms": 21.5,
      "cost_usd": 0.001
    }
  ]
}
```

Required and ranked IDs must be unique within each list. The ranked list includes exactly the context selected for that ticket, so different depths are allowed. Words count the supplied context. Omit missing latency, cost or answer measurements. Use zero only for an actual zero measurement. The gate trusts these supplied measurements and the corpus fingerprint.

## Default checks

A ticket is complete when the ranked list includes every required ID. The gate rejects loss of any previously complete ticket, even when another ticket improves. It also recomputes the mean fraction of required IDs retrieved per ticket and rejects a decline. The JSON report lists individual recall decreases, including partial misses. An offsetting gain can mask a partial loss in the mean.

If either run includes an answer label, both runs must provide a boolean `answer_correct` on every row. A previously correct answer becoming incorrect fails the gate. Set `--require-answers` to reject runs with no labels.

## Choose limits

All ceilings are inclusive. Timing, cost and word budgets are opt-in. For example, a team with a 400-word context target and measured response times might run the following command.

```bash
python scripts/gate_v23.py baseline.json candidate.json --max-mean-words 400 --max-p95-increase-ms 5
```

| Flag | Limit |
| --- | --- |
| `--max-lost` | Previously complete tickets lost. Default 0. |
| `--max-recall-drop` | Absolute decline in mean recall from 0 to 1. Default 0. A limit of 0.01 allows one percentage point. |
| `--max-answer-lost` | Previously correct answers lost. Default 0. |
| `--max-mean-words` | Mean candidate context length in words. |
| `--max-p95-ms`, `--max-mean-cost-usd` | Candidate 95th percentile latency in milliseconds and mean cost per query in USD. |
| `--max-p95-increase-ms`, `--max-mean-cost-increase-usd` | Candidate minus baseline for the corresponding metric. |

A requested ceiling needs measurements on every candidate ticket. An increase limit requires them in both runs. The 95th percentile uses linear interpolation at the zero-based position `0.95 × (n − 1)` in sorted measurements.

Exit code **0** means pass. **1** means a quality check or budget failed, including a missing required measurement. **2** means a malformed file, invalid limit, or incomparable input such as a changed question, required set, ticket ID, split or corpus fingerprint. The `--json` report gives both summaries, candidate-minus-baseline deltas, failure reasons and affected ticket IDs.
