# Selection vs verification: recorded runs

Runs of `python -m evals.selection_verification` (#152). No row from a learned backend is recorded here yet.

## Offline baselines (no weights, no key)

```bash
uv run python -m evals.selection_verification --model random --seed 152
uv run python -m evals.selection_verification --model rule --reference
```

Agents `c4da7c3` (main), 2026-12-11, CPU. 30 tickets, 150 verification items (120 incorrect candidates). Both
baselines answer the verification in the two-option choice form. No failures.

| backend | selection acc. | threshold | balanced acc. | false-accept | false-accept on selected |
|---|---|---|---|---|---|
| `random` (seed 152) | 16.7% | 0.5 | 50.0% | 100.0% | 100.0% |
| `random` (seed 152) | 16.7% | 0.7 | 50.0% | 0.0% | 0.0% |
| `random` (seed 152) | 16.7% | 0.9 | 50.0% | 0.0% | 0.0% |
| `rule` (keywords) | 56.7% | 0.5 | 72.9% | 10.8% | 0.0% |
| `rule` (keywords) | 56.7% | 0.7 | 72.9% | 10.8% | 0.0% |
| `rule` (keywords) | 56.7% | 0.9 | 72.9% | 10.8% | 0.0% |

`random` is uniform, so `p(yes)` is 0.5 on every verification: at threshold 0.5 it accepts every candidate, and above
0.5 it rejects every candidate. `rule` answers one-hot, so thresholds do not change it; it selected 17 tickets
correctly, and on those it never accepted a wrong candidate, because its verification follows the same keyword route.
Its reference-answer arm is identical to its plain arm, since the keyword rule ignores the rules text. These rows show
the harness runs end to end; they say nothing about learned backends.

## Intended first learned-backend runs

```bash
uv run python -m evals.selection_verification --model laya --reference --json laya-sv.json
uv run python -m evals.selection_verification --model jev --reference --json jev-sv.json
```

Record here: the command, Agents SHA, backend and checkpoint, date, seed, verification form, and the table above for
both arms. This box had neither in-process Laya weights nor a Jev key when the harness landed, so no numbers are
invented. Do not copy percentages from arXiv:2612.12159 as Agents results.

See [docs/selection-verification.md](../../selection-verification.md) for the items and metrics.
