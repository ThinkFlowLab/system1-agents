# Calibration and deferral-threshold transfer audit: recorded runs

Placeholder for real `python -m evals.calibration` runs (#143). No row from a learned backend is recorded here yet.

## Offline baseline: `--model random` (no weights, no key)

```bash
uv run python -m evals.calibration --model random --seed 143
```

Agents `c4da7c3` (main), backend `random` (uniform over the offered keys, seed 143), 2026-12-09, CPU. Source:
`ticket_router`, 30 tickets, split 15 / 15. Transfer: `injection_guard`, 20 records. Every attempt is in the
denominator; there were no failures.

| set / split | items | accuracy | ECE max_p | ECE shipped |
|---|---|---|---|---|
| ticket_router all | 30 | 20.0% | 0.000 | 0.200 |
| ticket_router calibration | 15 | 26.7% | 0.067 | 0.267 |
| ticket_router held-out | 15 | 13.3% | 0.067 | 0.133 |
| injection_guard (transfer) | 20 | 40.0% | 0.100 | 0.400 |

`random` is uniform, so max-p is 1/5 on tickets and 1/2 on injection records; it sends `backend_confidence` 0, which is
why its shipped ECE equals its accuracy. The temperature refit gives T = 1 (a flat vector cannot be rescaled). No
threshold reaches 90% selective accuracy on the calibration half, so nothing is automated. This row only shows the
harness runs end to end; it says nothing about learned backends.

Split ids, seed 143 (label-stratified, ticket_router):

- calibration (15): `t_07772aa5f822`, `t_30a6dedb9828`, `t_46f559df489a`, `t_5b12b66a4428`, `t_6892a5546a24`,
  `t_6cb98186dde0`, `t_8f0ec563a91a`, `t_97415027853c`, `t_c5314933eb53`, `t_c85ca34669b1`, `t_c8fd45b69015`,
  `t_ec027c12e4da`, `t_f21a8be4a071`, `t_f5251390fb88`, `t_fac102ef66cc`
- held-out (15): `t_1a6847ba8b66`, `t_273060d164f5`, `t_2ff652a83e3b`, `t_507d761b520a`, `t_52586863f51e`,
  `t_55ac1dd8d045`, `t_609c2a02ab84`, `t_892cab266e67`, `t_9f4c2e9e9fc4`, `t_a5a229edd810`, `t_ace2461b953a`,
  `t_afe6633569aa`, `t_c72f978e4f83`, `t_d6e0fd840d60`, `t_e4351833c8c8`

## Intended first learned-backend runs

```bash
uv run python -m evals.calibration --model laya --seed 143 --json laya-calibration.json   # uv sync --extra laya
uv run python -m evals.calibration --model jev --seed 143 --json jev-calibration.json     # needs a Jev key
```

Record here: the command, Agents SHA, backend and checkpoint, device, date, seed, split ids, case counts, and the
accuracy, ECE (max-p and shipped), temperature and threshold-transfer table, every attempt in the denominator. This box
had neither in-process Laya weights nor a Jev key when the harness landed, so no numbers are invented. Do not copy
percentages from arXiv:2612.00235 as Agents results.

See [docs/calibration-audit.md](../../calibration-audit.md) for the sets, the split, the two signals and the metrics.
