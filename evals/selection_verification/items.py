# coding: utf-8
"""Paired selection / verification items built from the 30 ticket-router tickets (#152).

For every ticket:

- **selection**: the ticket exactly as the ticket-router agent asks it (same observation, the five queues, the same
  rules), one choice whose right key is the ticket's gold queue;
- **verification**: the same ticket plus one candidate queue, once per queue in the fixed ``QUEUES`` order, so five
  verification items per ticket: one correct candidate (the gold queue) and four incorrect ones. The candidate sits in
  a fixed position, a ``candidate_queue`` field added after the agent's observation, and the question text is fixed:
  ``Is "<queue>" the right queue for this ticket?``.

A noul-capable backend is asked the verification as a noul. ``random`` and ``rule`` answer choice questions only, so for
them the same statement is asked as a two-option choice (``yes`` / ``no``); the form is recorded in the report.

The optional reference-answer arm appends ``The correct queue for this ticket is "<gold>".`` to the rules of the
verification questions. It is reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from s1a.agents import ticket_router
from s1a.config import ROOT

TICKETS = ticket_router.DEFAULT_DATASET
QUEUES = tuple(ticket_router.QUEUES)
VERIFY_OPTIONS = {"yes": "The candidate queue is the right queue for this ticket", "no": "It is not"}


def shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def statement(candidate: str) -> str:
    return f'Is "{candidate}" the right queue for this ticket?'


@dataclass(frozen=True)
class Ticket:
    id: str
    state: dict[str, Any]
    gold: str


@dataclass(frozen=True)
class Verification:
    id: str
    ticket_id: str
    state: dict[str, Any]
    candidate: str
    correct: bool  # the candidate is the ticket's gold queue
    rules: str

    @property
    def question(self) -> str:
        return statement(self.candidate)


def load_tickets(path: Path = TICKETS) -> list[Ticket]:
    tickets = []
    for row in ticket_router.load_tickets(path):
        ticket = {key: row[key] for key in ticket_router.PUBLIC_FIELDS if key in row}
        tickets.append(
            Ticket(
                id=str(row["id"]),
                state={"ticket": ticket, "progress": {"ticket_id": row["id"]}},
                gold=str(row["label"]),
            )
        )
    if not tickets:
        raise ValueError(f"{path}: no tickets")
    return tickets


def verifications(tickets: list[Ticket], *, reference: bool = False) -> list[Verification]:
    """Five verification items per ticket, in ticket order then ``QUEUES`` order. Deterministic."""
    out = []
    for ticket in tickets:
        for candidate in QUEUES:
            rules = f"{ticket_router.RULES} {statement(candidate)}"
            if reference:
                rules += f' The correct queue for this ticket is "{ticket.gold}".'
            out.append(
                Verification(
                    id=f"{ticket.id}:{candidate}",
                    ticket_id=ticket.id,
                    state={
                        **ticket.state,
                        "candidate_queue": {"key": candidate, "description": ticket_router.QUEUES[candidate]},
                    },
                    candidate=candidate,
                    correct=candidate == ticket.gold,
                    rules=rules,
                )
            )
    return out
