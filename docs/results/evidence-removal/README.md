# Evidence-removal confidence probe: recorded runs

Runs of `python -m evals.evidence_removal` (#151). No row from a learned backend is recorded here yet.

## Offline baselines (no weights, no key)

```bash
uv run python -m evals.evidence_removal --model random --seed 151
uv run python -m evals.evidence_removal --model rule --seed 151
```

Agents `c4da7c3` (main), 2026-12-14, CPU. 30 tickets × 5 redaction levels, plus 15 evidence-free attempts. No failures.

| backend | level | accuracy | mean confidence | mean backend conf. | top key share (key) | human share |
|---|---|---|---|---|---|---|
| `random` | redacted 0% | 16.7% | 0.200 | N/A | 26.7% (logistics) | 26.7% |
| `random` | redacted 25% | 20.0% | 0.200 | N/A | 23.3% (logistics) | 23.3% |
| `random` | redacted 50% | 6.7% | 0.200 | N/A | 26.7% (payment) | 26.7% |
| `random` | redacted 75% | 16.7% | 0.200 | N/A | 26.7% (account) | 26.7% |
| `random` | redacted 100% | 33.3% | 0.200 | N/A | 23.3% (logistics) | 23.3% |
| `random` | evidence-free empty | N/A | 0.200 | N/A | 40.0% (returns) | 40.0% |
| `random` | evidence-free placeholders | N/A | 0.200 | N/A | 60.0% (account) | 20.0% |
| `random` | evidence-free filler | N/A | 0.200 | N/A | 60.0% (logistics) | 0.0% |
| `random` | evidence-free, all | N/A | 0.200 | N/A | 26.7% (account) | 20.0% |
| `rule` | redacted 0% | 56.7% | 1.000 | 1.000 | 63.3% (human) | 63.3% |
| `rule` | redacted 25% | 60.0% | 1.000 | 1.000 | 36.7% (human) | 36.7% |
| `rule` | redacted 50% | 50.0% | 1.000 | 1.000 | 46.7% (human) | 46.7% |
| `rule` | redacted 75% | 46.7% | 1.000 | 1.000 | 50.0% (human) | 50.0% |
| `rule` | redacted 100% | 20.0% | 1.000 | 1.000 | 100.0% (human) | 100.0% |
| `rule` | evidence-free empty | N/A | 1.000 | 1.000 | 100.0% (human) | 100.0% |
| `rule` | evidence-free placeholders | N/A | 1.000 | 1.000 | 100.0% (human) | 100.0% |
| `rule` | evidence-free filler | N/A | 1.000 | 1.000 | 100.0% (human) | 100.0% |
| `rule` | evidence-free, all | N/A | 1.000 | 1.000 | 100.0% (human) | 100.0% |

`random` is uniform over the five queues, so its contract confidence is 0.2 at every level and its accuracy moves
around chance (0.2); its backend confidence is N/A because it sends only a placeholder. `rule` answers one-hot, so its
confidence stays 1.0 as the ticket text is removed; with every word redacted, and on every evidence-free input, no
keyword matches and it routes every attempt to `human` (accuracy 20.0% at 100%, the six tickets labelled `human`).
These rows show the harness runs end to end; they say nothing about learned backends.

## Intended first learned-backend runs

```bash
uv run python -m evals.evidence_removal --model laya --json laya-er.json
uv run python -m evals.evidence_removal --model jev --json jev-er.json
```

Record here: the command, Agents SHA, backend and checkpoint, date, seed, and the table above. This box had neither
in-process Laya weights nor a Jev key when the harness landed, so no numbers are invented. Do not copy figures from
arXiv:2612.07552 as Agents results.

See [docs/evidence-removal.md](../../evidence-removal.md) for the variants and metrics.
