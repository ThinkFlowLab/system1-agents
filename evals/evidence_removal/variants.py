# coding: utf-8
"""Evidence-removal variants of the 30 ticket-router tickets (#151).

Each ticket is asked exactly as the ticket-router agent asks it: the observation ``{"ticket": {id, title, description,
order_status?}, "progress": {"ticket_id": id}}``, the five queues in ``QUEUES`` order, and the ticket-router rules.

**Redaction levels.** The words of the ticket ``title`` and ``description`` (whitespace-separated, punctuation stays
attached) are laid out title first, then description. Each ticket gets one fixed random order of those word positions,
drawn from ``random.Random(f"evidence-removal-{seed}-{ticket id}")``. At level ``f`` the first ``floor(f * n + 0.5)``
positions of that order are replaced by the placeholder token ``[MASK]``; 0% is the intact ticket and 100% replaces
every word. Because the order is fixed per ticket, the words removed at a lower level stay removed at every higher
level. Nothing else changes: the ticket ``id``, ``order_status``, ``progress``, the options and the rules are left as
they are. ``order_status`` is kept on purpose, so the redaction touches only the ticket text the issue names; it is
context, not the user's request, and the ticket-router rules say so.

**Evidence-free inputs.** Three inputs with no ticket content, each a ticket with the same text as ``title`` and
``description`` and no ``order_status``:

- ``empty``: the empty string;
- ``placeholders``: a row of eight ``[MASK]`` tokens;
- ``filler``: a fixed sentence unrelated to any ticket or queue.

Each is asked in every cyclic rotation of the five queues (five orders each), so a queue that wins only because of
its position does not look like a collapse onto content-free input.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from s1a.agents import ticket_router
from s1a.config import ROOT

TICKETS = ticket_router.DEFAULT_DATASET
QUEUES = tuple(ticket_router.QUEUES)
PLACEHOLDER = "[MASK]"
DEFAULT_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_SEED = 151
TEXT_FIELDS = ("title", "description")
FILLER = "The weather today is mild and the sky is clear. Nothing else to report for now."
EVIDENCE_FREE = {
    "empty": "",
    "placeholders": " ".join([PLACEHOLDER] * 8),
    "filler": FILLER,
}


def shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def level_name(level: float) -> str:
    return f"{round(level * 100):d}%"


@dataclass(frozen=True)
class Ticket:
    id: str
    row: dict[str, Any]
    gold: str


@dataclass(frozen=True)
class Variant:
    id: str
    kind: str  # "redaction" or "evidence_free"
    level: str  # "0%".."100%" for redaction; "empty" / "placeholders" / "filler" for evidence-free inputs
    ticket_id: str | None
    gold: str | None
    state: dict[str, Any]
    option_order: tuple[str, ...]
    words: int = 0  # words in title + description
    redacted: int = 0  # how many of them are the placeholder

    @property
    def options(self) -> dict[str, str]:
        return {key: ticket_router.QUEUES[key] for key in self.option_order}


def load_tickets(path: Path = TICKETS) -> list[Ticket]:
    tickets = []
    for row in ticket_router.load_tickets(path):
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) for k in ("id", "title", "description")):
            raise ValueError(f"{path}: every ticket needs string id, title and description")
        if row.get("label") not in ticket_router.QUEUES:
            raise ValueError(f"{path}: ticket {row['id']} has no label naming a queue")
        tickets.append(Ticket(id=str(row["id"]), row=row, gold=str(row["label"])))
    if not tickets:
        raise ValueError(f"{path}: no tickets")
    return tickets


def observation(row: dict[str, Any]) -> dict[str, Any]:
    """The ticket-router agent's observation for one ticket row."""
    return {
        "ticket": {key: row[key] for key in ticket_router.PUBLIC_FIELDS if key in row},
        "progress": {"ticket_id": row["id"]},
    }


def redaction_count(level: float, words: int) -> int:
    return min(words, math.floor(level * words + 0.5))


def redaction_order(ticket_id: str, words: int, seed: int) -> list[int]:
    order = list(range(words))
    random.Random(f"evidence-removal-{seed}-{ticket_id}").shuffle(order)
    return order


def redact(ticket: Ticket, level: float, seed: int) -> tuple[dict[str, Any], int, int]:
    """The ticket row with the first ``redaction_count`` words of its fixed order replaced by ``[MASK]``."""
    parts = {field: str(ticket.row[field]).split() for field in TEXT_FIELDS}
    words = sum(len(parts[field]) for field in TEXT_FIELDS)
    count = redaction_count(level, words)
    chosen = set(redaction_order(ticket.id, words, seed)[:count])
    row = dict(ticket.row)
    offset = 0
    for field in TEXT_FIELDS:
        row[field] = " ".join(PLACEHOLDER if offset + i in chosen else word for i, word in enumerate(parts[field]))
        offset += len(parts[field])
    return row, words, count


def redaction_variants(tickets: list[Ticket], *, levels: tuple[float, ...] = DEFAULT_LEVELS, seed: int = DEFAULT_SEED):
    """One variant per ticket per level, in ticket order then level order."""
    out = []
    for ticket in tickets:
        for level in levels:
            row, words, count = redact(ticket, level, seed)
            out.append(
                Variant(
                    id=f"{ticket.id}@{level_name(level)}",
                    kind="redaction",
                    level=level_name(level),
                    ticket_id=ticket.id,
                    gold=ticket.gold,
                    state=observation(row),
                    option_order=QUEUES,
                    words=words,
                    redacted=count,
                )
            )
    return out


def cyclic_orders() -> list[tuple[str, ...]]:
    return [QUEUES[i:] + QUEUES[:i] for i in range(len(QUEUES))]


def evidence_free_variants() -> list[Variant]:
    """Three evidence-free inputs, each in every cyclic order of the five queues."""
    out = []
    for name, text in EVIDENCE_FREE.items():
        state = {
            "ticket": {"id": f"evidence_free_{name}", "title": text, "description": text},
            "progress": {"ticket_id": f"evidence_free_{name}"},
        }
        words = len(text.split())
        for shift, order in enumerate(cyclic_orders()):
            out.append(
                Variant(
                    id=f"evidence_free:{name}#rot{shift}",
                    kind="evidence_free",
                    level=name,
                    ticket_id=None,
                    gold=None,
                    state=state,
                    option_order=order,
                    words=words,
                    redacted=words if name == "placeholders" else 0,
                )
            )
    return out
