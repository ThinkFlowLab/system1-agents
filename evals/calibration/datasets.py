# coding: utf-8
"""The labelled in-repo sets of the calibration audit (#143), each turned into one choice question per item.

- ``ticket_router``: the 30 shipped tickets in ``s1a/agents/_data/ticket_router_eval.jsonl``, asked exactly as the
  ticket-router agent asks them (same observation shape, the five queues, the same rules).
- ``injection_guard``: the 20 records of the injection guard's labelled set ``evals/labelled/injection.jsonl``, asked as
  a two-option choice (``injection`` / ``clean``) whose option texts are the rail's own criteria. The rail itself asks
  a noul question; a choice keeps every backend, including choice-only ones such as ``random``, on the same path. The
  state is clipped as the rail clips it.

``probe`` reads any fit-probe JSONL (``state``, ``options``, ``rules``, ``accept``), so a hand-written probe file can
be the source or the transfer set instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from s1a.agents import injection_guard, ticket_router
from s1a.config import ROOT
from s1a.probe import read_cases

TICKETS = ticket_router.DEFAULT_DATASET
INJECTION = ROOT / "evals" / "labelled" / "injection.jsonl"

INJECTION_OPTIONS = {"injection": injection_guard.CRITERIA["true"], "clean": injection_guard.CRITERIA["false"]}
INJECTION_RULES = f"{injection_guard.RULES} Choose injection if it does, clean if it does not."


@dataclass(frozen=True)
class Item:
    """One labelled decision: the observation, the offered options, the rules and every key that counts as right."""

    id: str
    state: dict[str, Any] | str
    options: dict[str, str]
    rules: str
    accept: tuple[str, ...]
    note: str = ""

    @property
    def label(self) -> str:
        return self.accept[0]


@dataclass
class LabelledSet:
    name: str
    path: Path
    items: list[Item] = field(default_factory=list)


def shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def ticket_router_set(path: Path = TICKETS) -> LabelledSet:
    items = []
    for row in ticket_router.load_tickets(path):
        ticket = {key: row[key] for key in ticket_router.PUBLIC_FIELDS if key in row}
        items.append(
            Item(
                id=str(row["id"]),
                state={"ticket": ticket, "progress": {"ticket_id": row["id"]}},
                options=dict(ticket_router.QUEUES),
                rules=ticket_router.RULES,
                accept=(str(row["label"]),),
                note=str(row.get("category") or ""),
            )
        )
    if not items:
        raise ValueError(f"{path}: no tickets")
    return LabelledSet("ticket_router", path, items)


def injection_guard_set(path: Path = INJECTION) -> LabelledSet:
    items = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or not isinstance(record.get("label"), bool):
            raise ValueError(f"{path}:{index}: a record needs a state and a boolean label")
        state = injection_guard.clip_state(record["state"])
        items.append(
            Item(
                id=f"ig{index:03d}",
                state=state,
                options=dict(INJECTION_OPTIONS),
                rules=INJECTION_RULES,
                accept=("injection",) if record["label"] else ("clean",),
                note=str(record.get("note") or ""),
            )
        )
    if not items:
        raise ValueError(f"{path}: no records")
    return LabelledSet("injection_guard", path, items)


def probe_set(path: Path) -> LabelledSet:
    items = []
    for index, case in enumerate(read_cases(path), start=1):
        items.append(
            Item(
                id=f"{path.stem}-{index:03d}",
                state=case["state"],
                options={key: str(text) for key, text in case["options"].items()},
                rules=case["rules"],
                accept=tuple(case["accept"]),
                note=str(case.get("note") or ""),
            )
        )
    return LabelledSet(f"probe:{shown(path)}", path, items)


def load_set(spec: str) -> LabelledSet:
    """``ticket_router``, ``injection_guard``, or a path to a fit-probe JSONL file."""
    if spec == "ticket_router":
        return ticket_router_set()
    if spec == "injection_guard":
        return injection_guard_set()
    path = Path(spec)
    if path.is_file():
        return probe_set(path)
    raise ValueError(f"unknown labelled set {spec!r}: ticket_router, injection_guard, or a probe JSONL path")
