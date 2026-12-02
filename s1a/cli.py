# coding: utf-8
"""``s1a``: list the agents, run one by name with its own flags, or ask a decision model one choice question."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import s1a.console  # first: routes the harness logs to files before openjiuwen loads and logs to the console
from openjiuwen.core.common.exception.errors import BaseError

from s1a import config, probe
from s1a.decision_models import DecisionModel, build_model
from s1a import run as agents
from s1a.run import started_runner
from s1a.spec import Json

DECIDE_MODEL_NAMES = (
    "jev",
    "clm",
    "laya",
    "laya-served",
    "cua",
)  # the decision models that answer one question on their own: no env, no rule, no chance
PROBE_MODEL_NAMES = (
    *DECIDE_MODEL_NAMES,
    "llm",
)  # the probe also accepts the chat model, via ChatChoiceModel; ``decide`` does not


def parser() -> argparse.ArgumentParser:
    build = argparse.ArgumentParser(
        prog="s1a",
        description="S1A agents: System 1 decision models (TypeSafe Jev, Laya, Cua-S1) in the model slot of openJiuwen agents.",
    )
    commands = build.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="the registered agents, one name per line")
    run = commands.add_parser("run", help="run one agent; its own flags follow the name (--help lists them)")
    run.add_argument("agent", help=f"one of: {', '.join(agents.names())}")
    run.add_argument("flags", nargs=argparse.REMAINDER)
    decide = commands.add_parser(
        "decide",
        help="one choice question to a decision model: jev, clm or laya-served over HTTP, or laya and cua in process",
    )
    decide.add_argument("--state", required=True, help="a JSON object, or @path to a file holding one")
    decide.add_argument(
        "--option",
        action="append",
        required=True,
        metavar="KEY=DESCRIPTION",
        help="one candidate; repeat per option with a unique key",
    )
    decide.add_argument("--rules", required=True, help="the facts the model applies when it picks")
    decide.add_argument(
        "--model",
        choices=DECIDE_MODEL_NAMES,
        default="jev",
        help="who answers: jev, clm or laya-served over HTTP, laya and cua in process",
    )
    fit = commands.add_parser("probe", help="the fit probe: hand-written choice cases from a JSONL file")
    fit.add_argument(
        "cases",
        type=Path,
        help="JSONL, one case per line: state (object), options (key to text), rules, accept (list of right keys), note",
    )
    fit.add_argument(
        "--model",
        choices=PROBE_MODEL_NAMES,
        default="jev",
        help=(
            "who answers: jev, clm or laya-served over HTTP, laya and cua in process, "
            "or llm (the chat model in MODEL_NAME; needs OPENAI_API_KEY or LLM_API_KEY)"
        ),
    )
    fit.add_argument(
        "--order",
        metavar="reverse|shuffle:N|same:N",
        help=(
            "also ask every case with its options reversed, in N seeded shuffles, or N more times in file order "
            "(same:N, the non-determinism control); report the flip rate (#90)"
        ),
    )
    fit.add_argument(
        "--nudge",
        action="store_true",
        help=(
            "default and social-influence nudge susceptibility (#138): hold the product pair and option order "
            "fixed, vary only the nudge in the state (control, default preselection, social-influence label), "
            "and counterbalance the target; report target-choice rate, key flip vs control, and total variation"
        ),
    )
    fit.add_argument("--seed", type=int, default=None, help="with --order shuffle:N: the shuffle seed (default 0)")
    fit.add_argument(
        "--json",
        type=Path,
        metavar="PATH",
        help="with --order or --nudge: write the full summary here",
    )
    return build


def parse_state(text: str) -> dict[str, Any]:
    try:
        raw = Path(text[1:]).read_text(encoding="utf-8") if text.startswith("@") else text
        state = json.loads(raw)
    except (ValueError, OSError) as exc:
        raise ValueError(f"--state: {exc}") from exc
    if not isinstance(state, dict):
        raise ValueError("--state must be a JSON object")
    return state


def parse_options(items: list[str]) -> dict[str, str]:
    options: dict[str, str] = {}
    for item in items:
        key, sep, description = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--option needs KEY=DESCRIPTION, got {item!r}")
        if key in options:
            raise ValueError(f"--option repeats key {key!r}; use a unique key for each choice")
        options[key] = description
    return options


async def run_agent(name: str, flags: list[str]) -> Json:
    """One run with the Runner held for the process; the result is the one JSON line on stdout."""
    async with started_runner():
        result = await agents.run_by_name(name, flags)
    print(json.dumps(result, ensure_ascii=False))
    return result


async def decide(args: argparse.Namespace) -> dict[str, Any]:
    """One question through the model ``--model`` names; prints ``{"choice", "probabilities", "confidence", "ms"}``."""
    state, options = parse_state(args.state), parse_options(args.option)  # bad input is reported before any key check
    decision_model = build_model(args.model)
    try:
        answer = await probe.pick(decision_model, state=state, options=options, rules=args.rules)
    finally:
        await decision_model.close()
    print(json.dumps(answer, ensure_ascii=False))
    return answer


def _probe_model(model_name: str) -> DecisionModel:
    """A decision backend from ``build_model``, or the chat-model wrapper when ``model_name`` is ``llm``."""
    if model_name == "llm":
        from s1a.probe_nudge import ChatChoiceModel

        return ChatChoiceModel.from_env()
    return build_model(model_name)


async def run_probe(
    cases: Path,
    model_name: str,
    order: str | None = None,
    *,
    seed: int | None = None,
    json_path: Path | None = None,
    nudge: bool = False,
) -> dict[str, Any]:
    """The fit probe; with ``order``, the option-order check; with ``nudge``, the default / social-influence check."""
    if order is not None and nudge:
        raise ValueError("--nudge and --order cannot be used together")
    if seed is not None and order is None:
        raise ValueError("--seed only applies with --order")  # a usage error, not silently ignored
    if json_path is not None and order is None and not nudge:
        raise ValueError("--json only applies with --order or --nudge")
    if nudge:
        from s1a import probe_nudge

        read_nudge = probe_nudge.read_pairs(cases)
    else:
        read = probe.read_cases(cases)
    if order is not None:
        probe.parse_order(order)  # a bad --order is a usage error before any model loads
    seed = 0 if seed is None else seed
    decision_model = _probe_model(model_name)
    try:
        if nudge:
            from s1a import probe_nudge

            summary = await probe_nudge.run(read_nudge, decision_model)
        elif order is None:
            summary = await probe.run(read, decision_model)
        else:
            summary = await probe.run_order(read, decision_model, order, seed=seed)
    finally:
        await decision_model.close()
    if nudge:
        from s1a import probe_nudge

        print(probe_nudge.render(summary))
        if json_path is not None:
            json_path.write_text(json.dumps({"model": model_name, **summary}, ensure_ascii=False, indent=1) + "\n")
    elif order is None:
        print(probe.render(summary))
    else:
        print(probe.render_order(summary))
        if json_path is not None:
            json_path.write_text(json.dumps({"model": model_name, **summary}, ensure_ascii=False, indent=1) + "\n")
    return summary


def main(argv: list[str]) -> int:
    """Exit 0 when the command ran (a run that returns ok:false included), 1 for a run, key, model or file error or a
    probe verdict other than fits, 2 for a usage error: an unknown agent, bad flags, a malformed --state, --option,
    @file or cases file. A flag argparse rejects prints its usage block; every other non-zero exit is one line on
    stderr."""
    config.load_env()
    args = parser().parse_args(argv)
    try:
        match args.command:
            case "list":
                print("\n".join(agents.names()))
            case "run":
                asyncio.run(run_agent(args.agent, args.flags))
            case "decide":
                asyncio.run(decide(args))
            case "probe":
                summary = asyncio.run(
                    run_probe(
                        args.cases,
                        args.model,
                        args.order,
                        seed=args.seed,
                        json_path=args.json,
                        nudge=args.nudge,
                    )
                )
                if args.nudge:
                    return 0  # a measurement, not a fit verdict
                return 0 if summary["verdict"] == "fits" else 1
    except (agents.UnknownAgent, ValueError) as exc:  # JSONDecodeError is a ValueError
        print(exc, file=sys.stderr)
        return 2
    except (RuntimeError, OSError, BaseError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def entry() -> None:
    sys.exit(main(sys.argv[1:]))


if __name__ == "__main__":
    s1a.console.utf8_console()
    entry()
