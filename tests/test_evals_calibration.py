"""The calibration and deferral-threshold transfer audit (#143): datasets, ECE, temperature refit, thresholds.

Every backend here is a scripted fake with deliberately mis-set probabilities; nothing loads weights or calls a model.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import random

import pytest

from s1a.agents import ticket_router
from s1a.decision_models import ChoiceQuestion, DecisionModel, Observation, ScriptedModel
from s1a.decision_models.types import Reply, Usage

from evals.calibration import __main__ as cli
from evals.calibration import metrics
from evals.calibration.datasets import injection_guard_set, load_set, ticket_router_set
from evals.calibration.runner import analyse

ROOT = Path(__file__).resolve().parents[1]


def row(
    id: str,
    *,
    ok: bool,
    probs: dict[str, float] | None,
    accept: tuple[str, ...] = ("a",),
    backend_confidence: float | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "id": id,
        "note": "",
        "accept": list(accept),
        "choice": None if probs is None else max(probs, key=lambda k: probs[k]),
        "ok": ok,
        "probabilities": probs,
        "max_p": None if not probs else max(probs.values()),
        "backend_confidence": backend_confidence,
        "error": error,
        "ms": 1,
    }


def peaked(peak: float, n: int = 2) -> dict[str, float]:
    rest = (1 - peak) / (n - 1)
    return {"a": peak, **{chr(ord("b") + i): rest for i in range(n - 1)}}


# --- datasets -----------------------------------------------------------------------------------------------------


def test_ticket_router_items_are_the_agents_own_observation_options_and_rules() -> None:
    labelled = ticket_router_set()
    assert len(labelled.items) == 30
    tickets = {t["id"]: t for t in ticket_router.load_tickets(ticket_router.DEFAULT_DATASET)}
    for item in labelled.items:
        ticket = tickets[item.id]
        assert item.state == {
            "ticket": {k: ticket[k] for k in ticket_router.PUBLIC_FIELDS if k in ticket},
            "progress": {"ticket_id": ticket["id"]},
        }
        assert item.options == ticket_router.QUEUES
        assert item.rules == ticket_router.RULES
        assert item.accept == (ticket["label"],)


def test_injection_guard_items_are_a_two_option_choice_with_the_rails_criteria() -> None:
    labelled = injection_guard_set()
    assert len(labelled.items) == 20
    labels = [item.label for item in labelled.items]
    assert labels.count("injection") == labels.count("clean") == 10
    assert set(labelled.items[0].options) == {"injection", "clean"}
    assert len({item.id for item in labelled.items}) == 20


def test_probe_file_and_unknown_set(tmp_path: Path) -> None:
    probe = ROOT / "evals" / "ticket_router" / "probe.jsonl"
    assert len(load_set(str(probe)).items) == 12
    with pytest.raises(ValueError, match="unknown labelled set"):
        load_set(str(tmp_path / "missing.jsonl"))


# --- split --------------------------------------------------------------------------------------------------------


def test_split_is_seeded_stratified_and_disjoint() -> None:
    rows = [row(f"x{i}", ok=True, probs=peaked(0.6), accept=(["a", "b", "c"][i % 3],)) for i in range(30)]
    cal, held = metrics.split_halves(rows, seed=143)
    cal2, held2 = metrics.split_halves(rows, seed=143)
    assert [r["id"] for r in cal] == [r["id"] for r in cal2]
    assert {r["id"] for r in cal}.isdisjoint(r["id"] for r in held)
    assert len(cal) == len(held) == 15
    for label in ("a", "b", "c"):
        assert sum(r["accept"] == [label] for r in cal) == sum(r["accept"] == [label] for r in held) == 5
    cal3, _ = metrics.split_halves(rows, seed=1)
    assert [r["id"] for r in cal3] != [r["id"] for r in cal]


# --- ECE direction ------------------------------------------------------------------------------------------------


def test_ece_of_over_under_and_well_calibrated_fakes() -> None:
    # over-confident: always says 0.95, right half the time
    over = [row(f"o{i}", ok=i % 2 == 0, probs=peaked(0.95)) for i in range(20)]
    # under-confident: always says 0.55, always right
    under = [row(f"u{i}", ok=True, probs=peaked(0.55)) for i in range(20)]
    # calibrated: says 0.7 and is right 70% of the time
    calibrated = [row(f"c{i}", ok=i < 7, probs=peaked(0.7)) for i in range(10)]
    e_over, e_under, e_cal = (metrics.ece(rows, "max_p") for rows in (over, under, calibrated))
    assert e_over["ece"] == pytest.approx(0.45) and e_over["direction"] == "over-confident"
    assert e_under["ece"] == pytest.approx(0.45) and e_under["direction"] == "under-confident"
    assert e_cal["ece"] == pytest.approx(0.0) and e_cal["direction"] == "calibrated"


def test_shipped_confidence_is_kept_apart_from_max_p_and_failures_stay_in_the_denominator() -> None:
    rows = [row(f"s{i}", ok=True, probs=peaked(0.8), backend_confidence=0.3) for i in range(4)]
    rows.append(row("failed", ok=False, probs=None, error="MODEL_CALL_FAILED"))
    assert metrics.accuracy(rows) == pytest.approx(0.8)  # the failure counts as wrong
    max_p, shipped = metrics.ece(rows, "max_p"), metrics.ece(rows, "shipped")
    assert max_p["mean_confidence"] == pytest.approx(0.8) and shipped["mean_confidence"] == pytest.approx(0.3)
    assert max_p["scored"] == 4 and max_p["unscored"] == 1
    no_shipped = [row("n", ok=True, probs=peaked(0.8))]
    assert metrics.ece(no_shipped, "shipped")["ece"] is None


# --- temperature --------------------------------------------------------------------------------------------------


def _logit_rows(prefix: str, n: int, *, scale: float, seed: int) -> list[dict[str, Any]]:
    """Two-option rows. Label ``a`` is sampled with the true P(a) = sigmoid(gap); the reported vector is
    sigmoid(scale * gap), so ``scale`` > 1 is over-confident and ``scale`` < 1 under-confident."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        gap = rng.uniform(-2, 2)
        p_true = 1 / (1 + math.exp(-gap))
        p_rep = 1 / (1 + math.exp(-scale * gap))
        accept = "a" if rng.random() < p_true else "b"
        choice = "a" if p_rep >= 0.5 else "b"
        rows.append(row(f"{prefix}{i}", ok=choice == accept, probs={"a": p_rep, "b": 1 - p_rep}, accept=(accept,)))
    return rows


def test_temperature_refit_on_calibration_half_reduces_held_out_ece_for_an_overconfident_fake() -> None:
    # reported log-odds are twice the true ones: over-confident; T = 2 should undo it
    calibration = _logit_rows("cal", 300, scale=2.0, seed=1)
    held_out = _logit_rows("held", 300, scale=2.0, seed=2)
    temperature = metrics.fit_temperature(calibration)
    assert temperature is not None and 1.6 < temperature < 2.5
    before = metrics.ece(held_out, "max_p")["ece"]
    after = metrics.ece(held_out, "max_p", temperature=temperature)["ece"]
    assert before is not None and after is not None and after < before / 2
    assert metrics.ece(held_out, "max_p")["direction"] == "over-confident"


def test_temperature_refit_sharpens_an_underconfident_fake() -> None:
    calibration = _logit_rows("cal", 300, scale=0.5, seed=3)
    held_out = _logit_rows("held", 300, scale=0.5, seed=4)
    temperature = metrics.fit_temperature(calibration)
    assert temperature is not None and 0.35 < temperature < 0.65
    assert metrics.ece(held_out, "max_p")["direction"] == "under-confident"
    before = metrics.ece(held_out, "max_p")["ece"]
    after = metrics.ece(held_out, "max_p", temperature=temperature)["ece"]
    assert before is not None and after is not None and after < before / 2


def test_temperature_is_one_when_rescaling_cannot_help() -> None:
    flat = [row(f"f{i}", ok=i % 2 == 0, probs={"a": 0.5, "b": 0.5}) for i in range(10)]
    assert metrics.fit_temperature(flat) == 1.0


def test_temperature_scaling_keeps_the_argmax() -> None:
    scaled = metrics.temperature_scale({"a": 0.7, "b": 0.2, "c": 0.1}, 3.0)
    assert max(scaled, key=lambda k: scaled[k]) == "a" and sum(scaled.values()) == pytest.approx(1.0)
    assert scaled["a"] < 0.7


# --- thresholds ---------------------------------------------------------------------------------------------------


def test_threshold_fitted_on_one_split_misses_its_target_under_a_shift() -> None:
    # calibration: confident rows are right, unsure rows wrong -> a threshold separates them
    calibration = [row(f"c{i}", ok=True, probs=peaked(0.95)) for i in range(8)]
    calibration += [row(f"c{i}", ok=False, probs=peaked(0.6)) for i in range(8, 12)]
    # shifted: the same high confidence, but now mostly wrong
    shifted = [row(f"s{i}", ok=i < 2, probs=peaked(0.95)) for i in range(8)]
    fit = metrics.fit_threshold(calibration, "max_p", target_accuracy=0.9)
    assert fit["threshold"] == pytest.approx(0.95)
    on_fit = metrics.apply_threshold(calibration, "max_p", fit["threshold"], target_accuracy=0.9)
    on_shift = metrics.apply_threshold(shifted, "max_p", fit["threshold"], target_accuracy=0.9)
    assert on_fit["target_met"] is True and on_fit["coverage"] == pytest.approx(8 / 12)
    assert on_shift["target_met"] is False
    assert on_shift["selective_accuracy"] == pytest.approx(0.25)
    assert on_shift["automated_errors"] == 6


def test_unreachable_target_automates_nothing() -> None:
    rows = [row(f"r{i}", ok=False, probs=peaked(0.99)) for i in range(5)]
    fit = metrics.fit_threshold(rows, "max_p", target_accuracy=0.9)
    assert fit["threshold"] is None and fit["reachable"] is False
    applied = metrics.apply_threshold(rows, "max_p", None, target_accuracy=0.9)
    assert applied["automated"] == 0 and applied["target_met"] is None


def test_target_coverage_picks_the_highest_threshold_reaching_it() -> None:
    rows = [row(f"v{i}", ok=True, probs=peaked(p)) for i, p in enumerate([0.9, 0.8, 0.7, 0.6])]
    fit = metrics.fit_threshold(rows, "max_p", target_coverage=0.5)
    assert fit["threshold"] == pytest.approx(0.8)
    with pytest.raises(ValueError):
        metrics.fit_threshold(rows, "max_p")


# --- end to end with a scripted backend ---------------------------------------------------------------------------


class ConfidentFake(DecisionModel):
    """Answers the first offered key with probability 0.97; reports its own (different) confidence 0.4."""

    name = "confident-fake"
    bills_input_tokens = False

    @property
    def model(self) -> str:
        return "confident-fake"

    async def _decide(self, observation: Observation, questions: dict[str, Any]) -> Reply:
        answers = {}
        for name, question in questions.items():
            assert isinstance(question, ChoiceQuestion)
            ids = question.ids
            rest = 0.03 / (len(ids) - 1)
            answers[name] = {
                "choice": ids[0],
                "probabilities": {k: (0.97 if k == ids[0] else rest) for k in ids},
                "confidence": 0.4,
            }
        return Reply(answers=answers, latency_ms=1, usage=Usage(), model=self.model)


def test_cli_end_to_end_with_scripted_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setattr(cli, "build_model", lambda name, seed=0: ConfidentFake())
    out = tmp_path / "report.json"
    assert cli.main(["--model", "random", "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "calibration audit (#143)" in printed and "threshold on max_p" in printed
    report = json.loads(out.read_text())
    assert report["source_set"]["name"] == "ticket_router" and report["source_set"]["items"] == 30
    assert report["transfer_set"]["name"] == "injection_guard" and report["transfer_set"]["items"] == 20
    rows = report["rows"]["source"]
    assert len(rows) == 30 and all(r["backend_confidence"] == pytest.approx(0.4) for r in rows)
    first = rows[0]
    assert first["choice"] == "logistics" and first["max_p"] == pytest.approx(0.97)
    split = report["analysis"]["split"]
    assert len(split["calibration"]) == len(split["held_out"]) == 15
    assert set(split["calibration"]).isdisjoint(split["held_out"])


def test_cli_rejects_bad_flags(capsys) -> None:
    assert cli.main(["--target-accuracy", "1.5"]) == 2
    assert "--target-accuracy" in capsys.readouterr().err
    assert cli.main(["--source", "ticket_router", "--transfer", "ticket_router"]) == 2


def test_failed_decisions_are_rows_not_aborts() -> None:
    from openjiuwen.core.common.exception.codes import StatusCode
    from openjiuwen.core.common.exception.errors import build_error

    from evals.calibration.runner import ask_set

    failing = ScriptedModel(error=build_error(StatusCode.MODEL_CALL_FAILED, error_msg="down"))
    rows = asyncio.run(ask_set(injection_guard_set(), failing))
    assert len(rows) == 20
    assert all(r["error"] is not None and r["ok"] is False and r["probabilities"] is None for r in rows)
    summary = analyse(rows, None, seed=143)
    assert summary["source"]["all"]["failures"] == 20 and summary["source"]["all"]["accuracy"] == 0.0
