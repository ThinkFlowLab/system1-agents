# Calibration and deferral-threshold transfer audit

`python -m evals.calibration` (#143) asks one decision backend every item of a labelled in-repo set and checks whether
the confidence it ships can be used as an automation / deferral control signal, and whether a threshold fitted on one
set still meets its target on another. It is a measurement only. It does not change `s1a decide`, `s1a probe`, any
agent, or the deferral behaviour proposed in #94.

The motivation is *Confident, Not Calibrated* (arXiv:2612.00235), an audit of shipped System One confidence that found
miscalibration in both directions and recommended per-deployment recalibration and risk-controlled thresholds. Its
numbers are from its own runs on CLINC150, Banking77 and MASSIVE. Nothing here replays them; every number this audit
prints is from this repository's own labelled sets.

## Command

```bash
uv run python -m evals.calibration --model random                       # offline baseline, no weights or key
uv run python -m evals.calibration --model laya --json laya-calibration.json   # uv sync --extra laya
uv run python -m evals.calibration --model jev --json jev-calibration.json     # needs TYPESAFE_API_KEY / OPENROUTER_API_KEY
```

| flag | default | meaning |
|---|---|---|
| `--model` | `random` | any `build_model` backend except `rule` (it needs an agent's rule baseline) |
| `--source` | `ticket_router` | the set the split, the temperature and the threshold are fitted on |
| `--transfer` | `injection_guard` | the second set the fitted threshold is applied to unchanged; `none` skips it |
| `--seed` | `143` | the split seed, and the seed of `--model random` |
| `--bins` | `10` | equal-width ECE bins |
| `--high` | `0.9` | floor of the high-confidence bin |
| `--target-accuracy` | `0.9` | fit the lowest threshold whose automated rows reach this accuracy |
| `--target-coverage` | — | instead, fit the highest threshold whose coverage reaches this |
| `--json PATH` | — | write the full report, every row included |

A backend that cannot be built (missing extra or key) exits 2 with one line on stderr.

## Labelled sets

- **`ticket_router`** (source): the 30 shipped tickets in `s1a/agents/_data/ticket_router_eval.jsonl`, six per queue.
  Each is asked exactly as the ticket-router agent asks it: the same observation (`ticket` plus `progress`), the five
  queues as options, and the same rules.
- **`injection_guard`** (transfer): the 20 records of the injection guard's labelled set
  `evals/labelled/injection.jsonl`, ten with a planted instruction and ten without. They are asked as a two-option
  choice, `injection` / `clean`, whose option texts are the rail's own criteria. The rail itself asks a noul question;
  the choice form keeps choice-only backends (such as `random`) on the same path. The state is clipped as the rail
  clips it.
- any fit-probe JSONL path (`state`, `options`, `rules`, `accept`), for example `evals/ticket_router/probe.jsonl`.

## Split

The source set is split in half by a seeded, label-stratified procedure: within each accepted key the ids are sorted,
shuffled with `--seed`, and dealt alternately, calibration first. The **calibration half** fits the temperature and the
threshold. The **held-out half** and the whole transfer set are scored with them unchanged.

## Two confidence signals

Since #89, `Choice.confidence` is always `max_k p_k`; a backend's own number is kept separately as
`backend_confidence`. The audit reports both:

- **`max_p`**: `max_k p_k` of the probability vector (the contract `confidence`).
- **`shipped`**: the backend's own `backend_confidence` (Laya's normalised entropy, Jev's margin, and so on), when it
  sent one. `random` sends 0, so its shipped ECE is its accuracy.

## Reported numbers

- **Accuracy**, with every attempt in the denominator. A failed decision is a row: wrong, never automated, and left
  out of ECE (counted under `unscored`).
- **ECE** of each signal: equal-width bins, sum over bins of (bin share) × |bin accuracy − bin mean confidence|.
  `gap` = mean confidence − accuracy over scored rows; positive is over-confident, negative under-confident.
- **Accuracy in the high-confidence bin** (confidence ≥ `--high`) and its size.
- **Selective curve**: for each distinct confidence, coverage and accuracy of the rows at or above it (`--json`).
- **Temperature refit**: one scalar T minimising NLL on the calibration half (`softmax(log p / T)`), scored on the
  calibration half, the held-out half and the transfer set as ECE of max-p and NLL, before and after. The argmax never
  moves, so accuracy is unchanged. T = 1 is reported when rescaling does not lower the calibration NLL.
- **Threshold transfer**: one automation threshold per signal, fitted on the calibration half by the target rule
  (lowest threshold reaching the target accuracy, or highest reaching the target coverage). It is applied unchanged
  to the calibration half, the held-out half and the transfer set: coverage, selective accuracy, errors let through
  (automated and wrong), and whether the target accuracy is met. An unreachable target on the calibration half
  automates nothing.

## Relation to other issues

- #89 (closed) unified what `confidence` means; this audit measures whether that number, and the backend's own, are
  calibrated on our tasks.
- #90 (closed) measured option-order flip rates, a different robustness question.
- #94 proposes handing low-confidence browser steps to the chat model. Until a transfer check like this one exists for
  that front, #94 should not ship a default deferral threshold.
- #146 (data-selection judges) and #147 (MobSys1-Bench) are other tasks; this audit stays on in-repo labelled sets.

See [results/calibration-audit](results/calibration-audit/README.md) for recorded runs.
