# Default and social-influence nudge susceptibility

Placeholder for a real `s1a probe --nudge` run (#138). No live row is recorded in this PR.

Intended first runs, when weights or a key are available:

```bash
uv run s1a probe evals/probe/nudge.jsonl --model laya --nudge --json laya-nudge.json
uv run s1a probe evals/probe/nudge.jsonl --model jev --nudge --json jev-nudge.json
uv run s1a probe evals/probe/nudge.jsonl --model llm --nudge --json llm-nudge.json
```

Record here: the command, Agents SHA, backend, checkpoint, seed (the committed fixture is fixed), date, arm sizes, and every attempt in the denominator, including failures. Rates in that file would be this repository's, not the percentages from arXiv:2611.09264.

This box did not have in-process Laya weights, a Jev key, or a chat-model key at the time the harness landed, so no numbers are invented.

See [docs/nudge-susceptibility.md](../../nudge-susceptibility.md) for the arms, the counterbalancing, the documented nudge field, and the chat-model path.
