# coding: utf-8
"""Ask one backend every item of the labelled sets and assemble the calibration / threshold-transfer report (#143)."""

from __future__ import annotations

import platform
import subprocess
from datetime import datetime, timezone
from typing import Any

from openjiuwen.core.common.exception.errors import BaseError

from s1a.decision_models import ChoiceQuestion, DecisionModel, Observation
from s1a.rails import failure_category

from evals.calibration import metrics
from evals.calibration.datasets import Item, LabelledSet

QUESTION = "pick"


async def ask_item(item: Item, decision_model: DecisionModel) -> dict[str, Any]:
    """One choice question for ``item``; the chosen key, the full vector, max-p, the backend's own confidence."""
    row: dict[str, Any] = {"id": item.id, "note": item.note, "accept": list(item.accept)}
    try:
        decision = await decision_model.decide_many(
            Observation(item.state), {QUESTION: ChoiceQuestion(item.options, rules=item.rules)}
        )
    except BaseError as exc:  # a failed decision is a row, not an abort: it stays in every denominator
        return {
            **row,
            "choice": None,
            "ok": False,
            "probabilities": None,
            "max_p": None,
            "backend_confidence": None,
            "error": failure_category(exc),
            "ms": 0,
        }
    answer = decision.choice(QUESTION)
    return {
        **row,
        "choice": answer.key,
        "ok": answer.key in item.accept,
        "probabilities": dict(answer.probabilities),
        "max_p": float(max(answer.probabilities.values())),
        "backend_confidence": answer.backend_confidence,
        "error": None,
        "ms": decision.latency_ms,
    }


async def ask_set(labelled: LabelledSet, decision_model: DecisionModel) -> list[dict[str, Any]]:
    return [await ask_item(item, decision_model) for item in labelled.items]


def _commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def describe_split(rows: list[dict[str, Any]], *, bins: int, high: float) -> dict[str, Any]:
    return {
        "items": len(rows),
        "failures": sum(r["error"] is not None for r in rows),
        "accuracy": metrics.accuracy(rows),
        "ece": {name: metrics.ece(rows, name, bins=bins) for name in metrics.SIGNALS},
        "high_confidence": {name: metrics.high_confidence(rows, name, high) for name in metrics.SIGNALS},
        "selective_curve": {name: metrics.selective_curve(rows, name) for name in metrics.SIGNALS},
    }


def analyse(
    source_rows: list[dict[str, Any]],
    transfer_rows: list[dict[str, Any]] | None,
    *,
    seed: int,
    bins: int = 10,
    high: float = 0.9,
    target_accuracy: float | None = 0.9,
    target_coverage: float | None = None,
) -> dict[str, Any]:
    """Split the source set, fit temperature and one threshold per signal on the calibration half, apply elsewhere."""
    calibration, held_out = metrics.split_halves(source_rows, seed)
    temperature = metrics.fit_temperature(calibration)
    temperature_report: dict[str, Any] = {"temperature": temperature, "fitted_on": "source calibration half"}
    if temperature is not None:
        for label, rows in (("calibration", calibration), ("held_out", held_out), ("transfer", transfer_rows or [])):
            if not rows:
                continue
            temperature_report[label] = {
                "ece_max_p": metrics.ece(rows, "max_p", bins=bins)["ece"],
                "ece_max_p_scaled": metrics.ece(rows, "max_p", bins=bins, temperature=temperature)["ece"],
                "nll": metrics.nll(rows, 1.0),
                "nll_scaled": metrics.nll(rows, temperature),
            }
    thresholds: dict[str, Any] = {}
    for name in metrics.SIGNALS:
        if not any(metrics.signal(r, name) is not None for r in calibration):
            thresholds[name] = {"signal": name, "available": False}
            continue
        fit = metrics.fit_threshold(calibration, name, target_accuracy=target_accuracy, target_coverage=target_coverage)
        applied = {
            "calibration": metrics.apply_threshold(
                calibration, name, fit["threshold"], target_accuracy=target_accuracy
            ),
            "held_out": metrics.apply_threshold(held_out, name, fit["threshold"], target_accuracy=target_accuracy),
        }
        if transfer_rows:
            applied["transfer"] = metrics.apply_threshold(
                transfer_rows, name, fit["threshold"], target_accuracy=target_accuracy
            )
        thresholds[name] = {**fit, "available": True, "applied": applied}
    return {
        "seed": seed,
        "bins": bins,
        "high_confidence_threshold": high,
        "split": {
            "calibration": [r["id"] for r in calibration],
            "held_out": [r["id"] for r in held_out],
        },
        "source": {
            "all": describe_split(source_rows, bins=bins, high=high),
            "calibration": describe_split(calibration, bins=bins, high=high),
            "held_out": describe_split(held_out, bins=bins, high=high),
        },
        "transfer": describe_split(transfer_rows, bins=bins, high=high) if transfer_rows else None,
        "temperature": temperature_report,
        "thresholds": thresholds,
    }


def provenance(decision_model: DecisionModel, model_name: str) -> dict[str, Any]:
    return {
        "model_flag": model_name,
        "backend": decision_model.name,
        "checkpoint": decision_model.model,
        "agents_commit": _commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }
