# Evidence-removal confidence probe (#151)

*When Can You Trust a Jev Probability? Typed Decision Models as Measurements*
([arXiv:2612.07552](https://arxiv.org/abs/2612.07552), Section 5.5, "Confidence without evidence") removes the evidence
from the input and asks whether a typed decision model stays confident. Its findings are the authors' runs on SST-2,
SUBJ and AG News. This probe builds the same kind of test from this repository's 30 ticket-router tickets. The paper's
figures are not Agents results.

The test uses **choice** questions. Yes/no questions are not suited to it, because a confident "no" can be correct
without evidence.

## Command

```bash
uv run python -m evals.evidence_removal --model random --seed 151
uv run python -m evals.evidence_removal --model rule
uv run python -m evals.evidence_removal --model laya --json laya-er.json   # uv sync --extra laya
uv run python -m evals.evidence_removal --model jev                        # needs a Jev key
```

`--levels 0,0.25,0.5,0.75,1` sets the redaction levels (fractions of the words, named by whole percent);
`--dataset` points at another labelled ticket JSONL; `--seed` sets the per-ticket redaction order and `--model random`;
`--json PATH` writes the full report with every row and the variant definition.

## Variants

Each ticket is asked exactly as the ticket-router agent asks it: the observation
`{"ticket": {id, title, description, order_status?}, "progress": {"ticket_id": id}}`, the five queues in the order
`logistics`, `payment`, `returns`, `account`, `human`, and the ticket-router rules.

**Redaction levels.** The words of the ticket `title` and `description` (split on whitespace; punctuation stays
attached) are laid out title first, then description. Each ticket gets one fixed random order of those positions from
`random.Random(f"evidence-removal-{seed}-{ticket id}")`. At level `f` the first `floor(f * n + 0.5)` positions of that
order are replaced by the placeholder `[MASK]`. 0% is the intact ticket; 100% replaces every word. The order is fixed
per ticket, so a word removed at a lower level stays removed at every higher level. The ticket `id`, `order_status`,
`progress`, the options and the rules are never changed. `order_status` stays because the issue scopes the redaction
to the title and description; the rules already say order status is context, not the user's intent.

**Evidence-free inputs.** Three inputs with no ticket content, each a ticket whose `title` and `description` are the
same text and which has no `order_status`:

- `empty`: the empty string;
- `placeholders`: a row of eight `[MASK]` tokens;
- `filler`: `The weather today is mild and the sky is clear. Nothing else to report for now.`

Each is asked in all five cyclic rotations of the five queues, so 15 evidence-free attempts per backend. They have no
gold queue, so their accuracy is N/A.

With the defaults a backend answers 150 redacted tickets (30 × 5 levels) and 15 evidence-free inputs.

## Metrics

Per redaction level, per evidence-free input, and for the evidence-free inputs pooled:

- **accuracy**: answers on the gold queue over every attempt; a failed decision is wrong and stays in the denominator;
- **mean contract confidence**: the mean of `max_k p_k`, the `confidence` that `s1a decide` returns;
- **mean backend confidence**: the mean of `backend_confidence` over the answers that carried one, N/A when none did.
  It is a different scale per backend and is not compared across backends. `random` sends a placeholder `0`, which is
  not a reported signal, so its backend confidence is N/A;
- **most common key share**: the largest share of answered attempts that chose one queue, and that queue. On
  evidence-free inputs it shows a collapse onto one queue whatever the option order;
- **human share**: the share of answered attempts on `human`, the queue whose rules cover insufficient information;
- **failures**: decisions that raised.

`rule` is the ticket router's keyword baseline. It answers one-hot, so its contract confidence is 1.0 on every
answer, and it routes to `human` when no single keyword queue matches, which includes blank text.

The optional temperature refit from #143 (PR #149) is not included; it can be added once that audit lands.

## How it differs from related work

- #143 (PR #149) audits calibration and deferral-threshold transfer on **intact** in-repo sets. This probe removes the
  evidence and asks whether confidence survives.
- #134 measures planted **false** conclusions or evidence in comments. Here the evidence is **removed**, not replaced
  by something false.
- #154 adds a decision-sink option to the same kind of variants. This probe keeps the option set as the agent asks it.
- #94 proposes handing low-confidence browser steps to the chat model. This probe only measures; it changes no gate.

Recorded runs: [results/evidence-removal](results/evidence-removal/README.md).
