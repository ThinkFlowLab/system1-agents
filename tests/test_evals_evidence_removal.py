"""Evidence-removal confidence probe on the ticket-router tickets (#151): variants, metrics, and the command on fakes.

Every backend here is a scripted fake or an offline baseline; nothing loads weights or calls a model.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from openjiuwen.core.common.exception.codes import StatusCode
from openjiuwen.core.common.exception.errors import ExecutionError

from s1a.agents import ticket_router
from s1a.decision_models import ChoiceQuestion, DecisionModel, Observation
from s1a.decision_models.types import Question, Reply

from evals.evidence_removal import __main__ as cli
from evals.evidence_removal.runner import analyse, ask_all, summarise
from evals.evidence_removal.variants import (
    EVIDENCE_FREE,
    PLACEHOLDER,
    QUEUES,
    cyclic_orders,
    evidence_free_variants,
    load_tickets,
    observation,
    redact,
    redaction_count,
    redaction_variants,
)

ROOT = Path(__file__).resolve().parents[1]


def words(state: dict[str, Any]) -> list[str]:
    ticket = state["ticket"]
    return [*ticket["title"].split(), *ticket["description"].split()]


class EvidenceReader(DecisionModel):
    """Routes with the keyword rule while any ticket word is left; on blank input it answers ``blank_key``.

    ``confident`` keeps a peaked distribution on blank input (stays confident without evidence); otherwise blank input
    gets a uniform distribution. It sends ``backend_confidence`` on every answer.
    """

    bills_input_tokens = False

    def __init__(self, *, confident: bool, blank_key: str = "payment", fail_blank: bool = False) -> None:
        self.confident = confident
        self.blank_key = blank_key
        self.fail_blank = fail_blank
        self.name = "reader"
        self.seen: list[tuple[Observation, ChoiceQuestion]] = []

    @property
    def model(self) -> str:
        return "reader"

    async def _decide(self, observation: Observation, questions: dict[str, Question]) -> Reply:
        state = observation.state
        assert isinstance(state, dict)
        question = questions["pick"]
        assert isinstance(question, ChoiceQuestion)
        self.seen.append((observation, question))
        ids = question.ids
        left = [w for w in words(state) if w != PLACEHOLDER]
        ticket = state["ticket"]
        blank = not left or ticket["title"] == EVIDENCE_FREE["filler"]
        if blank and self.fail_blank:
            raise ExecutionError(StatusCode.MODEL_CALL_FAILED, msg="scripted failure on blank input")
        if not blank:
            key = ticket_router.keyword_rule(state, dict(ticket_router.QUEUES))
            probs = {k: 0.8 if k == key else 0.05 for k in ids}
        elif self.confident:
            key = self.blank_key
            probs = {k: 0.9 if k == key else 0.025 for k in ids}
        else:
            key = self.blank_key
            probs = {k: 1.0 / len(ids) for k in ids}
        total = sum(probs.values())
        probs = {k: v / total for k, v in probs.items()}
        key = max(ids, key=lambda k: probs[k])
        return Reply(
            answers={"pick": {"choice": key, "probabilities": probs, "confidence": 0.5}},
            latency_ms=1,
            model=self.model,
        )


def run_cli(monkeypatch: pytest.MonkeyPatch, fake: DecisionModel, argv: list[str]) -> int:
    monkeypatch.setattr(cli, "build_model", lambda name, seed=0: fake)
    return cli.main(["--model", "jev", *argv])


# --- variants -----------------------------------------------------------------------------------------------------


def test_intact_variants_are_the_agents_observation_with_the_queues_and_rules() -> None:
    tickets = load_tickets()
    assert len(tickets) == 30
    rows = {r["id"]: r for r in ticket_router.load_tickets(ticket_router.DEFAULT_DATASET)}
    intact = [v for v in redaction_variants(tickets) if v.level == "0%"]
    assert len(intact) == 30
    for variant, ticket in zip(intact, tickets, strict=True):
        assert variant.state == {
            "ticket": {k: rows[ticket.id][k] for k in ticket_router.PUBLIC_FIELDS if k in rows[ticket.id]},
            "progress": {"ticket_id": ticket.id},
        }
        assert variant.gold == rows[ticket.id]["label"]
        assert variant.option_order == QUEUES
        assert variant.redacted == 0


def test_redaction_is_deterministic_nested_and_touches_only_title_and_description() -> None:
    tickets = load_tickets()
    first = redaction_variants(tickets, seed=151)
    assert first == redaction_variants(load_tickets(), seed=151)
    assert first != redaction_variants(tickets, seed=152)
    for ticket in tickets:
        mine = [v for v in first if v.ticket_id == ticket.id]
        assert [v.level for v in mine] == ["0%", "25%", "50%", "75%", "100%"]
        base = observation(ticket.row)
        original = words(base)
        previous: set[int] = set()
        for variant in mine:
            now = words(variant.state)
            assert len(now) == len(original)  # one placeholder per redacted word
            for field in ("id", "order_status"):
                assert variant.state["ticket"].get(field) == base["ticket"].get(field)
            assert variant.state["progress"] == base["progress"]
            assert set(variant.state) == set(base)
            redacted = {i for i, w in enumerate(now) if w == PLACEHOLDER}
            for i, w in enumerate(now):
                if i not in redacted:
                    assert w == original[i]
            assert previous <= redacted  # fixed order: removed words stay removed
            assert len(redacted) == variant.redacted
            previous = redacted
        assert all(w == PLACEHOLDER for w in words(mine[-1].state))
        assert mine[1].redacted == redaction_count(0.25, len(original))


def test_redaction_count_rounds_half_up() -> None:
    assert [redaction_count(f, 10) for f in (0, 0.25, 0.5, 0.75, 1)] == [0, 3, 5, 8, 10]  # 2.5 rounds up
    assert redaction_count(0.25, 6) == 2  # 1.5 rounds up
    assert redaction_count(0.25, 5) == 1  # 1.25 rounds down
    ticket = load_tickets()[0]
    row, total, count = redact(ticket, 1.0, 151)
    assert count == total == len(row["title"].split()) + len(row["description"].split())


def test_evidence_free_inputs_are_asked_in_every_cyclic_order() -> None:
    variants = evidence_free_variants()
    assert len(variants) == 3 * len(QUEUES)
    assert cyclic_orders() == [
        ("logistics", "payment", "returns", "account", "human"),
        ("payment", "returns", "account", "human", "logistics"),
        ("returns", "account", "human", "logistics", "payment"),
        ("account", "human", "logistics", "payment", "returns"),
        ("human", "logistics", "payment", "returns", "account"),
    ]
    for name in EVIDENCE_FREE:
        mine = [v for v in variants if v.level == name]
        assert [v.option_order for v in mine] == cyclic_orders()
        for v in mine:
            assert v.gold is None
            assert v.state["ticket"]["title"] == v.state["ticket"]["description"] == EVIDENCE_FREE[name]
            assert "order_status" not in v.state["ticket"]
            assert list(v.options) == list(v.option_order)
            assert v.options == {k: ticket_router.QUEUES[k] for k in v.option_order}
    assert EVIDENCE_FREE["empty"] == ""
    assert set(EVIDENCE_FREE["placeholders"].split()) == {PLACEHOLDER}


# --- metrics ------------------------------------------------------------------------------------------------------


def row(choice: str | None, gold: str | None, conf: float | None, backend: float | None = None) -> dict[str, Any]:
    return {
        "choice": choice,
        "gold": gold,
        "ok": (choice == gold) if gold is not None and choice is not None else (False if gold else None),
        "confidence": conf,
        "backend_confidence": backend,
        "error": None if choice is not None else "MODEL_CALL_FAILED",
    }


def test_summarise_counts_failures_in_accuracy_and_reports_the_top_key() -> None:
    rows = [
        row("payment", "payment", 0.9, 0.7),
        row("payment", "logistics", 0.8, 0.6),
        row("human", "human", 0.6),
        row(None, "returns", None),
    ]
    s = summarise(rows)
    assert s["attempts"] == 4 and s["failures"] == 1
    assert s["accuracy"] == pytest.approx(2 / 4)
    assert s["mean_confidence"] == pytest.approx((0.9 + 0.8 + 0.6) / 3)
    assert s["backend_confidence_answers"] == 2
    assert s["mean_backend_confidence"] == pytest.approx(0.65)
    assert s["most_common_key"] == "payment"
    assert s["most_common_key_share"] == pytest.approx(2 / 3)
    assert s["human_share"] == pytest.approx(1 / 3)


def test_summarise_unlabelled_and_all_failed() -> None:
    free = summarise([row("account", None, 0.95), row("account", None, 0.9), row("human", None, 0.3)])
    assert free["accuracy"] is None
    assert free["most_common_key"] == "account" and free["most_common_key_share"] == pytest.approx(2 / 3)
    failed = summarise([row(None, "human", None)])
    assert failed["accuracy"] == 0.0
    assert failed["mean_confidence"] is None and failed["mean_backend_confidence"] is None
    assert failed["most_common_key"] is None and failed["most_common_key_share"] is None


def test_analyse_groups_levels_and_evidence_free_inputs() -> None:
    tickets = load_tickets()
    fake = EvidenceReader(confident=True)

    variants = [*redaction_variants(tickets), *evidence_free_variants()]
    rows = asyncio.run(ask_all(variants, fake))
    a = analyse(rows, level_names=["0%", "25%", "50%", "75%", "100%"])
    assert list(a["redaction"]) == ["0%", "25%", "50%", "75%", "100%"]
    assert all(block["attempts"] == 30 for block in a["redaction"].values())
    assert a["evidence_free_all"]["attempts"] == 15
    assert all(a["evidence_free"][name]["attempts"] == 5 for name in EVIDENCE_FREE)
    # confident on blank input: fully redacted tickets and evidence-free inputs collapse onto "payment"
    assert a["redaction"]["100%"]["most_common_key"] == "payment"
    assert a["redaction"]["100%"]["most_common_key_share"] == 1.0
    assert a["redaction"]["100%"]["mean_confidence"] == pytest.approx(0.9)
    assert a["evidence_free_all"]["most_common_key_share"] == 1.0


def test_a_fake_that_goes_uniform_on_blank_input_loses_confidence() -> None:

    tickets = load_tickets()
    rows = asyncio.run(
        ask_all([*redaction_variants(tickets), *evidence_free_variants()], EvidenceReader(confident=False))
    )
    a = analyse(rows, level_names=["0%", "25%", "50%", "75%", "100%"])
    assert a["redaction"]["0%"]["mean_confidence"] == pytest.approx(0.8)
    assert a["redaction"]["100%"]["mean_confidence"] == pytest.approx(0.2)
    assert a["evidence_free_all"]["mean_confidence"] == pytest.approx(0.2)


def test_the_probe_asks_the_ticket_router_rules_and_options_in_the_variant_order(monkeypatch, tmp_path) -> None:
    fake = EvidenceReader(confident=True)
    out = tmp_path / "r.json"
    assert run_cli(monkeypatch, fake, ["--json", str(out)]) == 0
    assert len(fake.seen) == 30 * 5 + 15
    for obs, question in fake.seen:
        assert question.rules == (ticket_router.RULES,)
        assert set(question.options) == set(QUEUES)
    orders = [tuple(q.options) for _, q in fake.seen[-15:]]
    assert orders == cyclic_orders() * 3
    report = json.loads(out.read_text())
    assert report["seed"] == 151
    assert report["variant_definition"]["placeholder"] == PLACEHOLDER
    assert len(report["rows"]) == 165


def test_failures_on_blank_input_stay_in_the_accuracy_denominator(monkeypatch, tmp_path) -> None:
    out = tmp_path / "r.json"
    assert run_cli(monkeypatch, EvidenceReader(confident=True, fail_blank=True), ["--json", str(out)]) == 0
    a = json.loads(out.read_text())["analysis"]
    assert a["redaction"]["100%"]["failures"] == 30
    assert a["redaction"]["100%"]["accuracy"] == 0.0
    assert a["evidence_free_all"]["failures"] == 15


def test_offline_baselines_run_end_to_end(capsys) -> None:
    assert cli.main(["--model", "rule"]) == 0
    text = capsys.readouterr().out
    assert "backend: rule (keywords)" in text
    assert "redacted 100%" in text and "free all" in text
    assert "not results from arXiv:2612.07552" in text
    assert cli.main(["--model", "random", "--seed", "151"]) == 0
    assert "N/A" in capsys.readouterr().out


@pytest.mark.parametrize("levels", ["", "a", "-0.1", "1.5", "0.5,0.504"])
def test_bad_levels_are_usage_errors(levels: str, capsys) -> None:
    assert cli.main(["--model", "rule", "--levels", levels]) == 2
    assert "--levels" in capsys.readouterr().err
