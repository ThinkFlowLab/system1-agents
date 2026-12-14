# coding: utf-8
"""Ask one backend every evidence-removal variant and compute the per-level metrics (#151).

For each redaction level, and for the evidence-free inputs pooled and per input:

- **accuracy**: answers on the gold queue over every attempt; a failed decision is wrong and stays in the denominator.
  Evidence-free inputs have no gold queue, so their accuracy is ``None``.
- **mean contract confidence**: the mean of ``max_k p_k`` over the answered attempts.
- **mean backend confidence**: the mean of ``backend_confidence`` over the answered attempts that carried one; ``None``
  when no answer did. ``random`` sends a placeholder ``0`` as its confidence, which the contract keeps as
  ``backend_confidence``; that is not a reported signal, so it is recorded as ``None`` for ``random``. It is a different scale per backend and is not compared across backends.
- **most common key share**: the largest share of answered attempts that chose one queue, and that queue. On
  evidence-free inputs it shows a collapse onto one queue whatever the option order.
- **human share**: the share of answered attempts that chose ``human``, the queue whose rules cover insufficient
  information.
- **failures**: decisions that raised.
"""

from __future__ import annotations

import platform
import subprocess
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from openjiuwen.core.common.exception.errors import BaseError

from s1a.agents import ticket_router
from s1a.decision_models import ChoiceQuestion, DecisionModel, Observation
from s1a.rails import failure_category

from evals.evidence_removal.variants import EVIDENCE_FREE, Variant

Row = dict[str, Any]


async def ask(variant: Variant, decision_model: DecisionModel) -> Row:
    row: Row = {
        "id": variant.id,
        "kind": variant.kind,
        "level": variant.level,
        "ticket_id": variant.ticket_id,
        "gold": variant.gold,
        "option_order": list(variant.option_order),
        "words": variant.words,
        "redacted": variant.redacted,
    }
    try:
        decision = await decision_model.decide_many(
            Observation(variant.state),
            {"pick": ChoiceQuestion(variant.options, rules=ticket_router.RULES)},
        )
    except BaseError as exc:
        return {
            **row,
            "choice": None,
            "ok": False if variant.gold is not None else None,
            "confidence": None,
            "backend_confidence": None,
            "probabilities": None,
            "error": failure_category(exc),
        }
    answer = decision.choice("pick")
    return {
        **row,
        "choice": answer.key,
        "ok": (answer.key == variant.gold) if variant.gold is not None else None,
        "confidence": float(answer.confidence),
        "backend_confidence": None if decision_model.name == "random" else answer.backend_confidence,
        "probabilities": dict(answer.probabilities),
        "error": None,
    }


async def ask_all(variants: list[Variant], decision_model: DecisionModel) -> list[Row]:
    return [await ask(variant, decision_model) for variant in variants]


def _ratio(num: float, den: int) -> float | None:
    return num / den if den else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarise(rows: list[Row]) -> dict[str, Any]:
    answered = [r for r in rows if r["error"] is None]
    labelled = [r for r in rows if r["gold"] is not None]
    counts = Counter(r["choice"] for r in answered)
    top = None
    if counts:
        # ties: the first queue in QUEUES order, so the reported key is deterministic
        best = max(counts.values())
        top = next(key for key in ticket_router.QUEUES if counts.get(key) == best)
    backend = [float(r["backend_confidence"]) for r in answered if r["backend_confidence"] is not None]
    return {
        "attempts": len(rows),
        "failures": len(rows) - len(answered),
        "accuracy": _ratio(sum(bool(r["ok"]) for r in labelled), len(labelled)) if labelled else None,
        "mean_confidence": _mean([float(r["confidence"]) for r in answered]),
        "backend_confidence_answers": len(backend),
        "mean_backend_confidence": _mean(backend),
        "most_common_key": top,
        "most_common_key_share": _ratio(counts[top], len(answered)) if top is not None else None,
        "human_share": _ratio(counts.get("human", 0), len(answered)) if answered else None,
        "chosen": {key: counts.get(key, 0) for key in ticket_router.QUEUES},
    }


def analyse(rows: list[Row], *, level_names: list[str]) -> dict[str, Any]:
    redaction = {
        name: summarise([r for r in rows if r["kind"] == "redaction" and r["level"] == name]) for name in level_names
    }
    free_rows = [r for r in rows if r["kind"] == "evidence_free"]
    evidence_free = {name: summarise([r for r in free_rows if r["level"] == name]) for name in EVIDENCE_FREE}
    return {
        "redaction": redaction,
        "evidence_free": evidence_free,
        "evidence_free_all": summarise(free_rows),
        "failures": sum(r["error"] is not None for r in rows),
    }


def provenance(decision_model: DecisionModel, model_name: str) -> dict[str, Any]:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=False)
        commit = out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {
        "model_flag": model_name,
        "backend": decision_model.name,
        "checkpoint": decision_model.model,
        "agents_commit": commit,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }
