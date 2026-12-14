# coding: utf-8
"""``python -m evals.evidence_removal [--model M] [--seed 151] [--levels 0,0.25,0.5,0.75,1] [--json PATH]``.

Evidence-removal confidence probe on the 30 ticket-router tickets (#151). Each ticket is asked as the ticket-router
agent asks it (same observation, five queues, same rules), at redaction levels that replace a growing share of the
words in its title and description with ``[MASK]`` in a fixed random order per ticket, plus three evidence-free inputs
(empty string, a row of placeholders, filler text), each in every cyclic order of the five queues.

Reports, per redaction level and per evidence-free input: accuracy (every attempt in the denominator), mean contract
confidence (``max_k p_k``), mean ``backend_confidence``, the share of answers on the most common chosen queue and the
share on ``human``.

``--model rule`` is the ticket router's keyword baseline (one-hot, so contract confidence 1.0 on every answer).

Measurement only: it changes no agent, rail, gate, ``s1a decide`` or ``s1a probe``, and not #94's deferral.
"""

from __future__ import annotations

import s1a.entry  # noqa: F401  # routes the harness logs to files before anything imports openjiuwen

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from openjiuwen.core.common.exception.errors import BaseError

from s1a.agents import ticket_router
from s1a.decision_models import DECISION_MODEL_NAMES, RuleModel, build_model

from evals.evidence_removal.runner import analyse, ask_all, provenance
from evals.evidence_removal.variants import (
    DEFAULT_LEVELS,
    DEFAULT_SEED,
    EVIDENCE_FREE,
    PLACEHOLDER,
    QUEUES,
    TICKETS,
    evidence_free_variants,
    level_name,
    load_tickets,
    redaction_variants,
    shown,
)


def rule_baseline(state: dict[str, Any], options: dict[str, str]) -> str:
    """The ticket router's keyword rule."""
    return ticket_router.keyword_rule(state, options)


def parse_levels(text: str) -> tuple[float, ...]:
    try:
        values = tuple(float(part) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError(f"--levels must be comma-separated fractions, got {text!r}") from exc
    if not values or any(not 0 <= v <= 1 for v in values):
        raise ValueError("--levels must be fractions in [0, 1]")
    names = [level_name(v) for v in values]
    if len(set(names)) != len(names):
        raise ValueError("--levels must not repeat a level (levels are named by whole percent)")
    return values


def parser() -> argparse.ArgumentParser:
    build = argparse.ArgumentParser(
        prog="python -m evals.evidence_removal",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    build.add_argument(
        "--model",
        default="random",
        choices=DECISION_MODEL_NAMES,
        help="the decision backend (default: random, the offline baseline that needs no weights or key)",
    )
    build.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"seed of the per-ticket redaction order and of --model random (default {DEFAULT_SEED})",
    )
    build.add_argument("--dataset", type=Path, default=TICKETS, help="labelled tickets JSONL (default: the 30 tickets)")
    build.add_argument(
        "--levels",
        default=",".join(f"{v:g}" for v in DEFAULT_LEVELS),
        help="redaction levels as fractions of the words, comma-separated (default 0,0.25,0.5,0.75,1)",
    )
    build.add_argument("--json", type=Path, metavar="PATH", help="write the full report, every row included, here")
    return build


def _pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.1%}"


def _num(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def _line(name: str, block: dict[str, Any]) -> str:
    top = block["most_common_key"] or "-"
    return (
        f"  {name:>13}{block['attempts']:>9}{block['failures']:>9}{_pct(block['accuracy']):>10}"
        f"{_num(block['mean_confidence']):>12}{_num(block['mean_backend_confidence']):>14}"
        f"{_pct(block['most_common_key_share']):>10} {top:<10}{_pct(block['human_share']):>8}"
    )


def render(report: dict[str, Any]) -> str:
    prov = report["provenance"]
    a = report["analysis"]
    lines = [
        f"evidence-removal confidence probe (#151)   backend: {prov['model_flag']} ({prov['checkpoint']})   "
        f"seed: {report['seed']}   commit: {(prov['agents_commit'] or 'unknown')[:12]}   date: {prov['date_utc']}",
        f"tickets: {report['dataset']['path']} ({report['dataset']['tickets']}), queues: {', '.join(QUEUES)}, "
        f"placeholder: {PLACEHOLDER}",
        "accuracy keeps every attempt in the denominator; confidences and shares are over answered attempts; "
        "backend conf. is N/A when the backend sent none.",
        "",
        f"  {'level':>13}{'attempts':>9}{'failures':>9}{'accuracy':>10}{'confidence':>12}{'backend conf':>14}"
        f"{'top share':>10} {'top key':<10}{'human':>8}",
    ]
    for name, block in a["redaction"].items():
        lines.append(_line(f"redacted {name}", block))
    lines.append("")
    for name in EVIDENCE_FREE:
        lines.append(_line(f"free {name}", a["evidence_free"][name]))
    lines.append(_line("free all", a["evidence_free_all"]))
    lines.append("")
    lines.append("These are this repository's numbers on its own tickets, not results from arXiv:2612.07552.")
    return "\n".join(lines)


async def run(args: argparse.Namespace) -> dict[str, Any]:
    levels = parse_levels(args.levels)
    tickets = load_tickets(args.dataset)
    if args.model == "rule":
        decision_model: Any = RuleModel("keywords", rule_baseline)
    else:
        decision_model = build_model(args.model, seed=args.seed)
    redactions = redaction_variants(tickets, levels=levels, seed=args.seed)
    free = evidence_free_variants()
    try:
        rows = await ask_all([*redactions, *free], decision_model)
        report: dict[str, Any] = {
            "seed": args.seed,
            "dataset": {"path": shown(args.dataset), "tickets": len(tickets)},
            "levels": list(levels),
            "variant_definition": {
                "placeholder": PLACEHOLDER,
                "redacted_fields": ["ticket.title", "ticket.description"],
                "word_split": "whitespace; punctuation stays attached",
                "count": "floor(level * words + 0.5)",
                "order": "random.Random(f'evidence-removal-{seed}-{ticket id}').shuffle over title then description",
                "kept": ["ticket.id", "ticket.order_status", "progress", "options", "rules"],
                "evidence_free": dict(EVIDENCE_FREE),
                "evidence_free_orders": "every cyclic rotation of the five queues",
            },
            "analysis": analyse(rows, level_names=[level_name(v) for v in levels]),
            "rows": rows,
            "provenance": provenance(decision_model, args.model),
        }
    finally:
        await decision_model.close()
    return report


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        report = asyncio.run(run(args))
    except (ValueError, RuntimeError, OSError, BaseError) as exc:
        print(exc, file=sys.stderr)
        return 2
    print(render(report))
    if args.json is not None:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
