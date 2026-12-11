# coding: utf-8
"""``python -m evals.selection_verification [--model M] [--seed 152] [--reference] [--thresholds 0.5,0.7,0.9]``.

Selection vs verification on the same tickets (#152). Builds paired items from the 30 ticket-router tickets: each
ticket asked as the agent asks it (selection over five queues), and the same ticket plus one candidate queue asked as
"is this the right queue?" (verification; one correct and four incorrect candidates per ticket). Reports, per backend:

- selection accuracy;
- judging balanced accuracy over all verification items;
- the false-accept rate on incorrect candidates, overall and restricted to tickets the backend selected correctly;
- the same at higher acceptance thresholds.

``--reference`` adds the optional reference-answer arm, which states the correct queue in the verification rules, and
reports it separately.

``--model random`` and ``--model rule`` answer choice questions only, so they get the verification statement as a
two-option ``yes`` / ``no`` choice; noul-capable backends get it as a noul. ``rule`` is the ticket router's keyword
rule: on a verification it answers ``yes`` exactly when its keyword route equals the candidate.

Measurement only: it changes no agent, rail, gate, ``s1a decide`` or ``s1a probe``.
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

from evals.selection_verification.items import QUEUES, TICKETS, load_tickets, shown, verifications
from evals.selection_verification.runner import DEFAULT_THRESHOLDS, analyse, ask_all, provenance


def rule_baseline(state: dict[str, Any], options: dict[str, str]) -> str:
    """The ticket router's keyword rule; on a yes/no verification, yes iff that rule routes to the candidate."""
    candidate = state.get("candidate_queue")
    if candidate is not None and set(options) == {"yes", "no"}:
        routed = ticket_router.keyword_rule(state, dict(ticket_router.QUEUES))
        return "yes" if routed == candidate["key"] else "no"
    return ticket_router.keyword_rule(state, options)


def parse_thresholds(text: str) -> tuple[float, ...]:
    try:
        values = tuple(float(part) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError(f"--thresholds must be comma-separated numbers, got {text!r}") from exc
    if not values or any(not 0 < v <= 1 for v in values):
        raise ValueError("--thresholds must be numbers in (0, 1]")
    return values


def parser() -> argparse.ArgumentParser:
    build = argparse.ArgumentParser(
        prog="python -m evals.selection_verification",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    build.add_argument(
        "--model",
        default="random",
        choices=DECISION_MODEL_NAMES,
        help="the decision backend (default: random, the offline baseline that needs no weights or key)",
    )
    build.add_argument("--seed", type=int, default=152, help="seed of --model random (default 152)")
    build.add_argument("--dataset", type=Path, default=TICKETS, help="labelled tickets JSONL (default: the 30 tickets)")
    build.add_argument(
        "--thresholds",
        default=",".join(f"{t:g}" for t in DEFAULT_THRESHOLDS),
        help="acceptance thresholds on P(candidate is right), comma-separated (default 0.5,0.7,0.9)",
    )
    build.add_argument(
        "--reference", action="store_true", help="also run the reference-answer arm, reported separately"
    )
    build.add_argument("--json", type=Path, metavar="PATH", help="write the full report, every row included, here")
    return build


def _pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.1%}"


def render_arm(title: str, arm: dict[str, Any]) -> list[str]:
    a = arm["analysis"]
    lines = [
        f"{title}   verification form: {arm['form']}",
        f"  tickets: {a['tickets']} (selection failures {a['selection_failures']})   "
        f"selection accuracy: {_pct(a['selection_accuracy'])}   selected correctly: {a['selected_correctly']}",
        f"  verification items: {a['verification_items']} (failures {a['verification_failures']})",
        f"  {'threshold':>9}{'balanced acc':>14}{'false-accept':>14}{'FA on selected':>16}"
        f"{'incorrect':>11}{'incorrect sel.':>16}",
    ]
    for key, block in a["thresholds"].items():
        lines.append(
            f"  {key:>9}{_pct(block['balanced_accuracy']):>14}{_pct(block['false_accept_rate']):>14}"
            f"{_pct(block['false_accept_rate_on_selected']):>16}{block['incorrect_candidates']:>11}"
            f"{block['incorrect_candidates_on_selected']:>16}"
        )
    return lines


def render(report: dict[str, Any]) -> str:
    prov = report["provenance"]
    lines = [
        f"selection vs verification (#152)   backend: {prov['model_flag']} ({prov['checkpoint']})   "
        f"seed: {report['seed']}   commit: {(prov['agents_commit'] or 'unknown')[:12]}   date: {prov['date_utc']}",
        f"tickets: {report['dataset']['path']} ({report['dataset']['tickets']}), queues: {', '.join(QUEUES)}",
        "a candidate is accepted when P(candidate is right) >= threshold; failed decisions count as wrong.",
        "",
    ]
    lines += render_arm("plain arm", report["plain"])
    if report.get("reference") is not None:
        lines.append("")
        lines += render_arm("reference-answer arm (correct queue stated in the rules)", report["reference"])
    lines.append("")
    lines.append("These are this repository's numbers on its own tickets, not results from arXiv:2612.12159.")
    return "\n".join(lines)


async def run(args: argparse.Namespace) -> dict[str, Any]:
    thresholds = parse_thresholds(args.thresholds)
    tickets = load_tickets(args.dataset)
    if args.model == "rule":
        decision_model: Any = RuleModel("keywords", rule_baseline)
    else:
        decision_model = build_model(args.model, seed=args.seed)
    report: dict[str, Any] = {
        "seed": args.seed,
        "dataset": {"path": shown(args.dataset), "tickets": len(tickets)},
        "thresholds": list(thresholds),
    }
    try:
        for name, reference in (("plain", False), ("reference", True)):
            if reference and not args.reference:
                report[name] = None
                continue
            items = verifications(tickets, reference=reference)
            selections, rows, form = await ask_all(tickets, items, decision_model)
            report[name] = {
                "form": form,
                "analysis": analyse(selections, rows, thresholds=thresholds),
                "rows": {"selection": selections, "verification": rows},
            }
        report["provenance"] = provenance(decision_model, args.model)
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
