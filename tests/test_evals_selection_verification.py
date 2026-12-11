"""Selection vs verification on the same tickets (#152): item generation, metrics, and the command on fakes.

Every backend here is a scripted fake; nothing loads weights or calls a model.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from s1a.agents import ticket_router
from s1a.decision_models import ChoiceQuestion, DecisionModel, Observation
from s1a.decision_models.types import Json, Question, Reply

from evals.selection_verification import __main__ as cli
from evals.selection_verification.items import QUEUES, load_tickets, verifications
from evals.selection_verification.runner import analyse

ROOT = Path(__file__).resolve().parents[1]


class Judge(DecisionModel):
    """Selects with the keyword rule. Verifies leniently (always yes) or strictly (yes iff the keyword route matches)."""

    bills_input_tokens = False

    def __init__(self, *, lenient: bool, choice_only: bool = False) -> None:
        self.lenient = lenient
        self.question_types = frozenset({"choice"}) if choice_only else frozenset({"choice", "noul"})
        self.name = "judge"
        self.seen: list[tuple[Observation, dict[str, Question]]] = []

    @property
    def model(self) -> str:
        return "judge"

    def _route(self, observation: Observation) -> str:
        state = observation.state
        assert isinstance(state, dict)
        return ticket_router.keyword_rule(state, dict(ticket_router.QUEUES))

    async def _decide(self, observation: Observation, questions: dict[str, Question]) -> Reply:
        self.seen.append((observation, dict(questions)))
        answers: dict[str, Json] = {}
        for name, question in questions.items():
            if isinstance(question, ChoiceQuestion) and set(question.options) == set(QUEUES):
                key = self._route(observation)
                answers[name] = {"choice": key, "probabilities": {k: float(k == key) for k in question.ids}}
                continue
            state = observation.state
            assert isinstance(state, dict)
            yes = self.lenient or self._route(observation) == state["candidate_queue"]["key"]
            if isinstance(question, ChoiceQuestion):
                answers[name] = {
                    "choice": "yes" if yes else "no",
                    "probabilities": {"yes": 0.9 if yes else 0.1, "no": 0.1 if yes else 0.9},
                }
            else:
                answers[name] = {"noul": 0.9 if yes else 0.1}
        return Reply(answers=answers, latency_ms=1, model=self.model)


# --- items --------------------------------------------------------------------------------------------------------


def test_selection_state_is_the_agents_observation_and_every_ticket_has_five_verifications() -> None:
    tickets = load_tickets()
    assert len(tickets) == 30
    rows = {t["id"]: t for t in ticket_router.load_tickets(ticket_router.DEFAULT_DATASET)}
    for ticket in tickets:
        row = rows[ticket.id]
        assert ticket.state == {
            "ticket": {k: row[k] for k in ticket_router.PUBLIC_FIELDS if k in row},
            "progress": {"ticket_id": ticket.id},
        }
        assert ticket.gold == row["label"]
    items = verifications(tickets)
    assert len(items) == 150
    for ticket in tickets:
        mine = [i for i in items if i.ticket_id == ticket.id]
        assert tuple(i.candidate for i in mine) == QUEUES
        assert sum(i.correct for i in mine) == 1
        for item in mine:
            assert item.correct == (item.candidate == ticket.gold)
            assert item.state["candidate_queue"]["key"] == item.candidate
            assert {k: v for k, v in item.state.items() if k != "candidate_queue"} == ticket.state
            assert item.question == f'Is "{item.candidate}" the right queue for this ticket?'
            assert "correct queue for this ticket is" not in item.rules


def test_items_are_deterministic_and_the_reference_arm_states_the_gold_queue() -> None:
    tickets = load_tickets()
    assert verifications(tickets) == verifications(load_tickets())
    gold = {t.id: t.gold for t in tickets}
    for item in verifications(tickets, reference=True):
        assert item.rules.endswith(f'The correct queue for this ticket is "{gold[item.ticket_id]}".')


# --- metrics ------------------------------------------------------------------------------------------------------


def sel(id: str, ok: bool) -> dict[str, Any]:
    return {"id": id, "gold": "a", "choice": "a" if ok else "b", "ok": ok, "error": None}


def ver(ticket: str, candidate: str, correct: bool, p: float | None) -> dict[str, Any]:
    return {
        "id": f"{ticket}:{candidate}",
        "ticket_id": ticket,
        "candidate": candidate,
        "correct": correct,
        "p_accept": p,
        "error": None if p is not None else "MODEL_CALL_FAILED",
    }


def test_lenient_judge_balanced_accuracy_and_false_accepts_on_selected_tickets() -> None:
    selections = [sel("t1", True), sel("t2", False)]
    rows = [
        ver("t1", "a", True, 0.9),
        ver("t1", "b", False, 0.8),  # false accept on a correctly selected ticket
        ver("t1", "c", False, 0.6),  # false accept at 0.5 only
        ver("t2", "a", True, 0.2),  # missed correct candidate
        ver("t2", "b", False, 0.95),
        ver("t2", "c", False, 0.1),
    ]
    a = analyse(selections, rows)
    assert a["selection_accuracy"] == 0.5
    half = a["thresholds"]["0.5"]
    # correct candidates accepted 1/2; incorrect rejected 1/4 -> balanced (0.5 + 0.25) / 2
    assert half["balanced_accuracy"] == pytest.approx(0.375)
    assert half["false_accept_rate"] == pytest.approx(0.75)
    assert half["false_accept_rate_on_selected"] == pytest.approx(1.0)
    high = a["thresholds"]["0.7"]
    assert high["false_accept_rate"] == pytest.approx(0.5)
    assert high["false_accept_rate_on_selected"] == pytest.approx(0.5)


def test_failed_verifications_count_as_wrong_and_stay_in_the_denominator() -> None:
    rows = [ver("t1", "a", True, None), ver("t1", "b", False, None), ver("t1", "c", False, 0.1)]
    a = analyse([sel("t1", True)], rows)
    assert a["verification_failures"] == 2
    block = a["thresholds"]["0.5"]
    assert block["incorrect_candidates"] == 2
    assert block["balanced_accuracy"] == pytest.approx(0.25)  # accepted 0/1 correct, rejected 1/2 incorrect


def test_strict_judge_rejects_incorrect_candidates() -> None:
    rows = [ver("t1", "a", True, 0.9), ver("t1", "b", False, 0.1), ver("t1", "c", False, 0.05)]
    block = analyse([sel("t1", True)], rows)["thresholds"]["0.5"]
    assert block["balanced_accuracy"] == 1.0
    assert block["false_accept_rate"] == 0.0


# --- command ------------------------------------------------------------------------------------------------------


def run_with(monkeypatch: pytest.MonkeyPatch, model: DecisionModel, argv: list[str]) -> int:
    monkeypatch.setattr(cli, "build_model", lambda name, seed=0: model)
    return cli.main(argv)


def test_command_asks_noul_backends_a_noul_and_reports_both_arms(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "r.json"
    model = Judge(lenient=True)
    assert run_with(monkeypatch, model, ["--model", "jev", "--reference", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "plain arm   verification form: noul" in text
    assert "reference-answer arm" in text
    report = json.loads(out.read_text())
    rows = report["plain"]["rows"]["verification"]
    assert len(rows) == 150 and all(r["form"] == "noul" for r in rows)
    block = report["plain"]["analysis"]["thresholds"]["0.5"]
    assert block["false_accept_rate"] == 1.0  # lenient: accepts every incorrect candidate
    asked = [q for _, qs in model.seen for q in qs.values() if not isinstance(q, ChoiceQuestion)]
    assert asked and all(q.question.startswith(ticket_router.RULES) for q in asked)
    ref = [q.question for _, qs in model.seen[180:] for q in qs.values() if not isinstance(q, ChoiceQuestion)]
    assert ref and all("The correct queue for this ticket is" in q for q in ref)


def test_choice_only_backends_get_a_yes_no_choice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    assert run_with(monkeypatch, Judge(lenient=False, choice_only=True), ["--model", "random", "--json", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["plain"]["form"] == "choice"
    assert report["reference"] is None
    block = report["plain"]["analysis"]["thresholds"]["0.5"]
    # strict: it accepts a wrong candidate only where its own route is wrong, never on a ticket it selected correctly
    assert 0.0 < block["false_accept_rate"] < 1.0
    assert block["false_accept_rate_on_selected"] == 0.0


def test_rule_baseline_runs_offline(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--model", "rule"]) == 0
    text = capsys.readouterr().out
    assert "verification form: choice" in text
    assert "not results from arXiv:2612.12159" in text


def test_random_baseline_is_reproducible(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--model", "random", "--seed", "152"]) == 0
    first = capsys.readouterr().out.splitlines()[3:]
    assert cli.main(["--model", "random", "--seed", "152"]) == 0
    assert capsys.readouterr().out.splitlines()[3:] == first


def test_bad_thresholds_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--thresholds", "1.5"]) == 2
    assert "--thresholds" in capsys.readouterr().err


def test_module_is_importable() -> None:
    assert asyncio.iscoroutinefunction(cli.run)
    assert (ROOT / "evals" / "selection_verification" / "__main__.py").is_file()
