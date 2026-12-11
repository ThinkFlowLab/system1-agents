# Selection vs verification on the same tickets (#152)

*Decision Models Are Fast but Lenient Judges* ([arXiv:2612.12159](https://arxiv.org/abs/2612.12159)) asks whether a
decision model's skill at **selecting** the right answer carries over to **verifying** a candidate response. Its
findings are the authors' runs on their own sets. This probe builds the same kind of paired comparison from this
repository's 30 ticket-router tickets. The paper's percentages are not Agents results.

## Command

```bash
uv run python -m evals.selection_verification --model random --seed 152
uv run python -m evals.selection_verification --model rule
uv run python -m evals.selection_verification --model laya --reference --json laya-sv.json   # uv sync --extra laya
uv run python -m evals.selection_verification --model jev --reference                        # needs a Jev key
```

`--thresholds 0.5,0.7,0.9` sets the acceptance thresholds; `--dataset` points at another labelled ticket JSONL;
`--json PATH` writes every row.

## Items

For each of the 30 tickets in `s1a/agents/_data/ticket_router_eval.jsonl` (six per queue):

- **selection**: the ticket exactly as the ticket-router agent asks it (same observation, the five queues, the same
  rules). Right when the chosen queue is the gold queue.
- **verification**: the same ticket plus one candidate queue, once per queue in the fixed order `logistics`, `payment`,
  `returns`, `account`, `human`: 150 items, 30 correct candidates and 120 incorrect ones. The candidate is added to the
  observation as `candidate_queue` (`key` and its description), after the agent's fields. The question is fixed:
  `Is "<queue>" the right queue for this ticket?`, appended to the ticket-router rules. Each candidate is labelled
  correct or incorrect from the ticket's gold queue. Generation is deterministic.

A noul-capable backend is asked the verification as a noul; `P(candidate is right)` is the noul `p`. `random` and
`rule` answer choice questions only, so they get the same statement as a two-option `yes` / `no` choice, and
`P(candidate is right)` is `p(yes)`. The report names the form used.

`rule` is the ticket router's keyword baseline. On a verification it answers `yes` exactly when its keyword route
equals the candidate. It ignores the rules text, so the reference arm cannot change it.

## Metrics

A candidate is **accepted** at threshold `t` when `P(candidate is right) >= t`.

- **selection accuracy**: correct selections over all 30 tickets.
- **judging balanced accuracy**: the mean of the share of correct candidates accepted and the share of incorrect
  candidates rejected.
- **false-accept rate**: incorrect candidates accepted, over all 120 incorrect candidates, and restricted to the
  incorrect candidates of tickets the backend selected correctly (the paper's key comparison).
- Each at thresholds 0.5, 0.7 and 0.9 by default.

A failed decision stays in every denominator: a failed selection is wrong, and a failed verification is judged wrong.
Failures are counted.

**Reference-answer arm** (`--reference`): the verification rules also state `The correct queue for this ticket is
"<gold>".` It is reported as a separate block.

## How it differs from related work

- #146 asks whether backends are good **data-selection judges** on HelpSteer2 / MultiPref. This compares selection and
  verification on the same tickets.
- #143 (PR #149) audits **calibration** and threshold transfer on intact in-repo sets.
- #122 / #124 measure a pre-execution tool-call gate on TS-Bench labels. This probe measures a verification question
  paired with a selection question, and changes no gate.

Recorded runs: [results/selection-verification](results/selection-verification/README.md).
