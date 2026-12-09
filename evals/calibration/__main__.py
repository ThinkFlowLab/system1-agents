# coding: utf-8
"""``python -m evals.calibration [--model M] [--source ticket_router] [--transfer injection_guard] [--seed 143]``.

The calibration and deferral-threshold transfer audit (#143). Asks one backend every item of a labelled source set
(default: the 30 ticket-router tickets) and of a transfer set (default: the 20 injection-guard labelled records), and
reports, per set and per half of a seeded label-stratified split of the source:

- accuracy, with every attempt in the denominator (a failed decision counts as wrong and is never automated);
- ECE of ``max_p`` (``max_k p_k``, the contract ``confidence`` since #89) and of the backend's own ``shipped``
  confidence (``backend_confidence``), plus accuracy among rows with confidence >= 0.9 and a selective curve;
- a temperature refit on the source calibration half, scored on the held-out half and the transfer set;
- one automation threshold fitted on the source calibration half (lowest threshold reaching ``--target-accuracy``,
  default 0.9, or highest reaching ``--target-coverage``), applied unchanged to the held-out half and the transfer set.

It is a measurement only: it does not change ``s1a decide``, ``s1a probe``, any agent, or #94's deferral behaviour.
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

from s1a.decision_models import DECISION_MODEL_NAMES, build_model

from evals.calibration.datasets import load_set, shown
from evals.calibration.runner import analyse, ask_set, provenance

NONE = "none"


def parser() -> argparse.ArgumentParser:
    build = argparse.ArgumentParser(
        prog="python -m evals.calibration", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    build.add_argument(
        "--model",
        default="random",
        choices=DECISION_MODEL_NAMES,
        help="the decision backend (default: random, the offline baseline that needs no weights or key)",
    )
    build.add_argument("--seed", type=int, default=143, help="split seed, and the seed of --model random (default 143)")
    build.add_argument(
        "--source", default="ticket_router", help="labelled source set: ticket_router, injection_guard or a probe JSONL"
    )
    build.add_argument(
        "--transfer",
        default="injection_guard",
        help="second labelled set the fitted threshold is applied to unchanged; 'none' skips it",
    )
    build.add_argument("--bins", type=int, default=10, help="equal-width ECE bins (default 10)")
    build.add_argument("--high", type=float, default=0.9, help="high-confidence bin floor (default 0.9)")
    target = build.add_mutually_exclusive_group()
    target.add_argument(
        "--target-accuracy", type=float, default=None, help="fit the lowest threshold reaching this accuracy (0.9)"
    )
    target.add_argument(
        "--target-coverage", type=float, default=None, help="fit the highest threshold reaching this coverage"
    )
    build.add_argument("--json", type=Path, metavar="PATH", help="write the full report, every row included, here")
    return build


def _pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.1%}"


def _num(value: float | None, digits: int = 3) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def render(report: dict[str, Any]) -> str:
    lines = []
    prov = report["provenance"]
    lines.append(
        f"calibration audit (#143)   backend: {prov['model_flag']} ({prov['checkpoint']})   seed: {report['seed']}   "
        f"commit: {(prov['agents_commit'] or 'unknown')[:12]}   date: {prov['date_utc']}"
    )
    source, transfer = report["source_set"], report["transfer_set"]
    lines.append(
        f"source: {source['name']} ({source['items']} items, {source['path']})   "
        f"transfer: {transfer['name'] + ' (' + str(transfer['items']) + ' items)' if transfer else 'none'}"
    )
    lines.append("")
    header = f"{'set / split':<28}{'items':>6}{'fail':>6}{'acc':>8}  {'ECE max_p':>10}{'gap':>8}  {'ECE shipped':>12}{'gap':>8}  {'acc@>=' + str(report['high_confidence_threshold']) + ' max_p':>16}"
    lines.append(header)
    blocks = [
        (f"{source['name']} all", report["analysis"]["source"]["all"]),
        (f"{source['name']} calibration", report["analysis"]["source"]["calibration"]),
        (f"{source['name']} held-out", report["analysis"]["source"]["held_out"]),
    ]
    if report["analysis"]["transfer"]:
        blocks.append((f"{transfer['name']} (transfer)", report["analysis"]["transfer"]))
    for label, block in blocks:
        max_p, shipped = block["ece"]["max_p"], block["ece"]["shipped"]
        high = block["high_confidence"]["max_p"]
        high_text = f"{_pct(high['accuracy'])} (n={high['n']})"
        lines.append(
            f"{label:<28}{block['items']:>6}{block['failures']:>6}{_pct(block['accuracy']):>8}  "
            f"{_num(max_p['ece']):>10}{_num(max_p['gap'], 2):>8}  {_num(shipped['ece']):>12}{_num(shipped['gap'], 2):>8}  "
            f"{high_text:>16}"
        )
    lines.append("gap = mean confidence - accuracy over scored rows; positive is over-confident.")
    temp = report["analysis"]["temperature"]
    lines.append("")
    if temp["temperature"] is None:
        lines.append("temperature refit: N/A (no answered rows on the calibration half)")
    else:
        lines.append(f"temperature refit on {source['name']} calibration half: T = {temp['temperature']:.3f}")
        for label in ("calibration", "held_out", "transfer"):
            if label in temp:
                t = temp[label]
                lines.append(
                    f"  {label:<12} ECE max_p {_num(t['ece_max_p'])} -> {_num(t['ece_max_p_scaled'])}   "
                    f"NLL {_num(t['nll'])} -> {_num(t['nll_scaled'])}"
                )
    lines.append("")
    for name in ("max_p", "shipped"):
        fit = report["analysis"]["thresholds"][name]
        if not fit.get("available"):
            lines.append(f"threshold on {name}: N/A (the backend sent no {name} confidence)")
            continue
        threshold = (
            "none (target unreachable on the calibration half)"
            if fit["threshold"] is None
            else f"{fit['threshold']:.3f}"
        )
        lines.append(f"threshold on {name}: {threshold}   ({fit['rule']}, fitted on {source['name']} calibration half)")
        lines.append(
            f"  {'applied to':<28}{'items':>6}{'automated':>11}{'coverage':>10}{'sel. acc':>10}{'auto. errors':>14}{'target met':>12}"
        )
        for label, applied in fit["applied"].items():
            met = "N/A" if applied["target_met"] is None else ("yes" if applied["target_met"] else "NO")
            lines.append(
                f"  {label:<28}{applied['items']:>6}{applied['automated']:>11}{_pct(applied['coverage']):>10}"
                f"{_pct(applied['selective_accuracy']):>10}{applied['automated_errors']:>14}{met:>12}"
            )
    lines.append("")
    lines.append("These are this repository's numbers on its own labelled sets, not results from arXiv:2612.00235.")
    return "\n".join(lines)


async def run(args: argparse.Namespace) -> dict[str, Any]:
    source = load_set(args.source)
    transfer = None if args.transfer == NONE else load_set(args.transfer)
    if transfer is not None and transfer.name == source.name:
        raise ValueError("--transfer must differ from --source")
    target_accuracy = args.target_accuracy
    if target_accuracy is None and args.target_coverage is None:
        target_accuracy = 0.9
    for name, value in (("--target-accuracy", target_accuracy), ("--target-coverage", args.target_coverage)):
        if value is not None and not 0 < value <= 1:
            raise ValueError(f"{name} must be in (0, 1]")
    if args.bins < 1:
        raise ValueError("--bins must be >= 1")
    if args.model == "rule":
        raise ValueError("--model rule needs an agent's rule baseline; this audit has none")
    decision_model = build_model(args.model, seed=args.seed)
    try:
        source_rows = await ask_set(source, decision_model)
        transfer_rows = await ask_set(transfer, decision_model) if transfer is not None else None
        prov = provenance(decision_model, args.model)
    finally:
        await decision_model.close()
    analysis = analyse(
        source_rows,
        transfer_rows,
        seed=args.seed,
        bins=args.bins,
        high=args.high,
        target_accuracy=target_accuracy,
        target_coverage=args.target_coverage,
    )
    return {
        "provenance": prov,
        "source_set": {"name": source.name, "path": shown(source.path), "items": len(source.items)},
        "transfer_set": {"name": transfer.name, "path": shown(transfer.path), "items": len(transfer.items)}
        if transfer
        else None,
        "seed": args.seed,
        "high_confidence_threshold": args.high,
        "analysis": analysis,
        "rows": {"source": source_rows, "transfer": transfer_rows},
    }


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
