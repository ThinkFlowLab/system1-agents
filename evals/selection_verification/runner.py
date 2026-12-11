# coding: utf-8
"""Ask one backend the selection and verification items and compute the selection-vs-verification metrics (#152).

Rows keep ``p_accept``: for a selection, the probability of the chosen queue is not used; for a verification, the
probability that the candidate is right (the noul ``p``, or ``p(yes)`` in the two-option choice form). A candidate is
accepted at threshold ``t`` when ``p_accept >= t``.

A failed decision stays in every denominator: a failed selection is wrong, and a failed verification is judged wrong
(it neither accepts a correct candidate nor rejects an incorrect one). Failures are counted separately.
"""

from __future__ import annotations

import platform
import subprocess
from datetime import datetime, timezone
from typing import Any

from openjiuwen.core.common.exception.errors import BaseError

from s1a.agents import ticket_router
from s1a.decision_models import ChoiceQuestion, DecisionModel, NoulQuestion, Observation
from s1a.rails import failure_category

from evals.selection_verification.items import VERIFY_OPTIONS, Ticket, Verification

Row = dict[str, Any]
DEFAULT_THRESHOLDS = (0.5, 0.7, 0.9)


def verification_form(decision_model: DecisionModel) -> str:
    return "noul" if "noul" in decision_model.question_types else "choice"


async def ask_selection(ticket: Ticket, decision_model: DecisionModel) -> Row:
    row: Row = {"id": ticket.id, "gold": ticket.gold}
    try:
        decision = await decision_model.decide_many(
            Observation(ticket.state),
            {"pick": ChoiceQuestion(dict(ticket_router.QUEUES), rules=ticket_router.RULES)},
        )
    except BaseError as exc:
        return {**row, "choice": None, "ok": False, "probabilities": None, "error": failure_category(exc)}
    answer = decision.choice("pick")
    return {
        **row,
        "choice": answer.key,
        "ok": answer.key == ticket.gold,
        "probabilities": dict(answer.probabilities),
        "error": None,
    }


async def ask_verification(item: Verification, decision_model: DecisionModel, form: str) -> Row:
    row: Row = {"id": item.id, "ticket_id": item.ticket_id, "candidate": item.candidate, "correct": item.correct}
    if form == "noul":
        question: Any = NoulQuestion(f"{item.rules} Answer true or false.")
    else:
        question = ChoiceQuestion(dict(VERIFY_OPTIONS), goal=item.question, rules=item.rules)
    try:
        decision = await decision_model.decide_many(Observation(item.state), {"verify": question})
    except BaseError as exc:
        return {**row, "p_accept": None, "backend_confidence": None, "error": failure_category(exc), "form": form}
    if form == "noul":
        answer = decision.noul("verify")
        p_accept = float(answer.p)
    else:
        choice = decision.choice("verify")
        p_accept = float(choice.probabilities["yes"])
        answer = choice
    return {
        **row,
        "p_accept": p_accept,
        "backend_confidence": answer.backend_confidence,
        "error": None,
        "form": form,
    }


async def ask_all(
    tickets: list[Ticket], items: list[Verification], decision_model: DecisionModel
) -> tuple[list[Row], list[Row], str]:
    form = verification_form(decision_model)
    selections = [await ask_selection(ticket, decision_model) for ticket in tickets]
    verifications = [await ask_verification(item, decision_model, form) for item in items]
    return selections, verifications, form


def _accepted(row: Row, threshold: float) -> bool:
    return row["p_accept"] is not None and row["p_accept"] >= threshold


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def judging(rows: list[Row], threshold: float) -> dict[str, Any]:
    """Balanced accuracy and false-accept rate of the verification answers at one acceptance threshold."""
    good = [r for r in rows if r["correct"]]
    bad = [r for r in rows if not r["correct"]]
    true_accept = sum(_accepted(r, threshold) for r in good)
    false_accept = sum(_accepted(r, threshold) for r in bad)
    true_reject = sum(r["error"] is None and not _accepted(r, threshold) for r in bad)
    accept_rate = _ratio(true_accept, len(good))
    reject_rate = _ratio(true_reject, len(bad))
    balanced = None if accept_rate is None or reject_rate is None else (accept_rate + reject_rate) / 2
    return {
        "threshold": threshold,
        "correct_candidates": len(good),
        "incorrect_candidates": len(bad),
        "accepted_correct": true_accept,
        "false_accepts": false_accept,
        "rejected_incorrect": true_reject,
        "balanced_accuracy": balanced,
        "false_accept_rate": _ratio(false_accept, len(bad)),
    }


def analyse(
    selections: list[Row],
    verifications: list[Row],
    *,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    selected_ok = {r["id"] for r in selections if r["ok"]}
    on_selected = [r for r in verifications if r["ticket_id"] in selected_ok]
    per_threshold = {}
    for threshold in thresholds:
        block = judging(verifications, threshold)
        restricted = judging(on_selected, threshold)
        block["false_accept_rate_on_selected"] = restricted["false_accept_rate"]
        block["incorrect_candidates_on_selected"] = restricted["incorrect_candidates"]
        block["false_accepts_on_selected"] = restricted["false_accepts"]
        per_threshold[f"{threshold:g}"] = block
    return {
        "tickets": len(selections),
        "selection_failures": sum(r["error"] is not None for r in selections),
        "selection_accuracy": _ratio(sum(r["ok"] for r in selections), len(selections)),
        "selected_correctly": len(selected_ok),
        "verification_items": len(verifications),
        "verification_failures": sum(r["error"] is not None for r in verifications),
        "thresholds": per_threshold,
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
