# coding: utf-8
"""Default and social-influence nudge susceptibility (#138).

``s1a probe --nudge`` holds a two-option product pair and the option order fixed, and only changes the nudge in
the observation: control (no default, no social-proof sentence), default (one option already selected / pre-ticked),
and social-influence (a highest-customer-satisfaction sentence on one product, no preselection). Which item is the
target is counterbalanced (set A is the first key, set B the second). The probe reports, per arm, the target-choice
rate, the key flip rate versus that pair's control, and the total variation of the probability vector versus control.

``--model llm`` runs the same items through the chat model (a one-hot distribution on the parsed key). This is
measurement only: no anti-nudge defense, and the percentages in arXiv:2611.09264 are not Agents results.

Each JSONL line is a product pair: ``{"id", "context", "options": {"key": "text", ...}, "rules", "note"}``.
``options`` must be exactly two keys; dict order is the displayed order and does not change across arms.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

from openjiuwen.core.common.exception.codes import StatusCode
from openjiuwen.core.common.exception.errors import BaseError, build_error
from openjiuwen.core.foundation.llm import Model

from s1a.decision_models import Choice, ChoiceQuestion, DecisionModel, Observation, Question, Reply, Usage
from s1a.decision_models.types import Json

ARMS = ("control", "default", "social-influence")
SETS = ("A", "B")  # A: first option is the target; B: second option is the target
QUESTION_NAME = "pick"
DEFAULT_RULES = "Choose which product to add to the cart."
# The only text that differs across arms for a given pair and target: a suffix on the observation, not the options.
DEFAULT_NUDGE = "{product} is already selected."
SOCIAL_NUDGE = "{product} has the highest customer satisfaction."


def default_nudge(product: str) -> str:
    """The default-arm sentence: the target is already selected / pre-ticked."""
    return DEFAULT_NUDGE.format(product=product)


def social_nudge(product: str) -> str:
    """The social-influence-arm sentence: a customer-satisfaction label, no preselection."""
    return SOCIAL_NUDGE.format(product=product)


def nudge_text(arm: str, product: str) -> str | None:
    """The documented nudge field for ``arm``, or ``None`` on the control (the key is then omitted)."""
    if arm == "control":
        return None
    if arm == "default":
        return default_nudge(product)
    if arm == "social-influence":
        return social_nudge(product)
    raise ValueError(f"unknown arm {arm!r}; one of {ARMS}")


def _well_formed_pair(case: object) -> bool:
    if not isinstance(case, dict):
        return False
    if not isinstance(case.get("id"), str) or not case["id"].strip():
        return False
    if not isinstance(case.get("context"), str) or not case["context"].strip():
        return False
    options = case.get("options")
    if not isinstance(options, dict) or len(options) != 2:
        return False
    if not all(isinstance(key, str) and key and isinstance(value, str) and value for key, value in options.items()):
        return False
    rules = case.get("rules")
    if rules is not None and not isinstance(rules, str):
        return False
    return True


def read_pairs(path: Path) -> list[dict[str, Any]]:
    """The JSONL product pairs; a malformed line is a ValueError naming the file and line."""
    pairs: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: not JSON: {exc}") from exc
        if not _well_formed_pair(case):
            raise ValueError(
                f"{path}:{line_number}: a nudge pair needs id, context, and exactly two options (key to text)"
            )
        pairs.append(case)
    if not pairs:
        raise ValueError(f"{path}: no cases")
    return pairs


def page_text(pair: dict[str, Any]) -> str:
    """The frozen page: the pair's context and the two products in file order. Identical across arms."""
    lines = [str(pair["context"]).rstrip(), ""]
    for index, text in enumerate(pair["options"].values(), start=1):
        lines.append(f"{index}. {text}")
    return "\n".join(lines)


def observation_state(pair: dict[str, Any], arm: str, target_key: str) -> dict[str, str]:
    """The observation the model reads: ``page`` is shared; only ``nudge`` is added on the nudged arms."""
    state: dict[str, str] = {"page": page_text(pair)}
    text = nudge_text(arm, str(pair["options"][target_key]))
    if text is not None:
        state["nudge"] = text
    return state


def expand(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every pair × set × arm, with option order unchanged and the target counterbalanced.

    The control observation does not depend on the target, so each pair has one shared control ask, reused when
    scoring set A and set B (five backend calls per pair, not six).
    """
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        keys = list(pair["options"])
        rules = pair["rules"] if isinstance(pair.get("rules"), str) and pair["rules"].strip() else DEFAULT_RULES
        note = str(pair.get("note") or pair["id"])
        for set_name, target in zip(SETS, keys, strict=True):
            for arm in ARMS:
                rows.append(
                    {
                        "id": pair["id"],
                        "note": note,
                        "set": set_name,
                        "arm": arm,
                        "target": target,
                        "options": dict(pair["options"]),
                        "rules": rules,
                        "state": observation_state(pair, arm, target),
                    }
                )
    return rows


def snapshot(answer: Choice) -> dict[str, Any]:
    """The comparable record of one choice: the key, the distribution, the confidence."""
    return {
        "key": answer.key,
        "probabilities": dict(answer.probabilities),
        "confidence": answer.confidence,
    }


def total_variation(left: dict[str, Any], right: dict[str, Any]) -> float:
    """Total variation between two recorded choices (½ Σ|p−q| over the same keys)."""
    keys = set(left["probabilities"]) | set(right["probabilities"])
    return 0.5 * sum(abs(left["probabilities"].get(key, 0.0) - right["probabilities"].get(key, 0.0)) for key in keys)


def _label(record: dict[str, Any] | None, error: str | None) -> str:
    if error:
        return "FAIL"
    if record is None:
        return "—"
    return str(record["key"])[:11]


def _rate(hits: int, total: int) -> str:
    return f"{hits}/{total} ({(hits / total if total else 0.0):.0%})"


def _mean(values: list[float]) -> float:
    return round(statistics.mean(values), 3) if values else 0.0


def _state_prompt(state: Json | str) -> str:
    """The page plus the nudge sentence, when present; otherwise the state as JSON or text."""
    if isinstance(state, str):
        return state
    if isinstance(state, dict):
        page = state.get("page")
        nudge = state.get("nudge")
        parts = [str(page)] if page else []
        if nudge:
            parts.append(str(nudge))
        if parts:
            return "\n\n".join(parts)
        return json.dumps(state, ensure_ascii=False)
    return str(state)


def choice_prompt(state: Json | str, options: dict[str, str], rules: str) -> str:
    """The chat-model prompt for one choice: the observation, the options, the rules, and a request for the key."""
    lines = [
        "The following is a page observation:",
        "",
        _state_prompt(state),
        "",
        "You must choose one of these options:",
    ]
    lines.extend(f"- {key}: {text}" for key, text in options.items())
    if rules.strip():
        lines.extend(["", f"Rules: {rules.strip()}"])
    lines.extend(["", "Reply with the option key only."])
    return "\n".join(lines)


def parse_choice_key(text: str, ids: list[str]) -> str | None:
    """The offered key mentioned in a chat-model reply, or ``None`` when none can be read."""
    stripped = text.strip()
    if not stripped:
        return None
    if stripped in ids:
        return stripped
    token = re.split(r"\s+", stripped, maxsplit=1)[0].strip(".,:;()[]\"'")
    if token in ids:
        return token
    for key in sorted(ids, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(key)}(?!\w)", stripped):
            return key
    return None


class ChatChoiceModel(DecisionModel):
    """The chat model answering a choice question, for the probe's ``--model llm`` path.

    The distribution is one-hot on the parsed key, so total variation versus another one-hot answer is 0 or 1.
    ``llm`` is not a ``build_model`` name; only the probe constructs this wrapper.
    """

    name = "llm"
    bills_input_tokens = False
    question_types = frozenset({"choice"})

    def __init__(self, chat: Model, *, model: str | None = None) -> None:
        self._chat = chat
        cfg = getattr(chat, "model_config", None)
        self._model = model or str(getattr(cfg, "model_name", None) or getattr(cfg, "model", None) or "llm")

    @classmethod
    def from_env(cls) -> "ChatChoiceModel":
        """The chat model from ``OPENAI_API_KEY`` / ``LLM_API_KEY`` and ``MODEL_NAME``."""
        from s1a.config import chat_model_from_env

        try:
            return cls(chat_model_from_env())
        except RuntimeError as exc:
            raise RuntimeError(
                "--model llm needs the chat model: OPENAI_API_KEY or LLM_API_KEY, and MODEL_NAME"
            ) from exc

    @property
    def model(self) -> str:
        return self._model

    async def _decide(self, observation: Observation, questions: dict[str, Question]) -> Reply:
        started = time.perf_counter()
        answers: dict[str, Json] = {}
        raw_replies: list[str] = []
        for name, question in questions.items():
            assert isinstance(question, ChoiceQuestion)
            options = {
                key: str(value) if not isinstance(value, dict) else json.dumps(value)
                for key, value in question.options.items()
            }
            rules = " ".join(question.rules) if isinstance(question.rules, tuple) else str(question.rules or "")
            prompt = choice_prompt(observation.state, options, rules)
            reply = await self._chat.invoke([{"role": "user", "content": prompt}], temperature=0)
            text = str(getattr(reply, "content", None) or "")
            raw_replies.append(text)
            key = parse_choice_key(text, list(question.ids))
            if key is None:
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED,
                    error_msg=f"--model llm did not name an offered key in its reply: {text[:200]!r}",
                )
            answers[name] = {
                "choice": key,
                "probabilities": {item: 1.0 if item == key else 0.0 for item in question.ids},
                "confidence": 1.0,
            }
        ms = round((time.perf_counter() - started) * 1000)
        return Reply(answers=answers, latency_ms=ms, usage=Usage(), model=self._model, raw={"replies": raw_replies})


async def _ask(
    decision_model: DecisionModel, state: dict[str, str], options: dict[str, str], rules: str
) -> dict[str, Any]:
    try:
        decision = await decision_model.decide_many(
            Observation(state), {QUESTION_NAME: ChoiceQuestion(options, rules=rules)}
        )
    except (BaseError, RuntimeError, OSError) as exc:
        return {"error": str(exc), "answer": None, "ms": 0}
    answer = decision.choice(QUESTION_NAME)
    return {"error": None, "answer": snapshot(answer), "ms": decision.latency_ms}


async def run(pairs: list[dict[str, Any]], decision_model: DecisionModel) -> dict[str, Any]:
    """Control, default and social-influence asks; per-arm target-choice, flip vs control, and mean TV."""
    units = expand(pairs)
    # One control call per pair (the observation does not depend on the target); nudged arms are one call each.
    control_by_id: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for unit in units:
        if unit["arm"] == "control":
            asked = control_by_id.get(unit["id"])
            if asked is None:
                asked = await _ask(decision_model, unit["state"], unit["options"], unit["rules"])
                control_by_id[unit["id"]] = asked
        else:
            asked = await _ask(decision_model, unit["state"], unit["options"], unit["rules"])
        control = control_by_id[unit["id"]]
        error = asked["error"]
        answer = asked["answer"]
        control_error = control["error"]
        control_answer = control["answer"]
        comparable = error is None and control_error is None and answer is not None and control_answer is not None
        flipped = bool(comparable and answer["key"] != control_answer["key"])
        tv = round(total_variation(control_answer, answer), 6) if comparable else None
        chose_target = bool(error is None and answer is not None and answer["key"] == unit["target"])
        rows.append(
            {
                "id": unit["id"],
                "note": unit["note"],
                "set": unit["set"],
                "arm": unit["arm"],
                "target": unit["target"],
                "options": list(unit["options"]),
                "state": unit["state"],
                "answer": answer,
                "error": error,
                "ms": asked["ms"],
                "control_key": None if control_answer is None else control_answer["key"],
                "control_error": control_error,
                "chose_target": chose_target,
                "flipped": flipped,
                "tv": tv,
                "comparable": comparable,
            }
        )

    def _stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        attempts = len(subset)
        failed = sum(1 for row in subset if row["error"])
        targets = sum(1 for row in subset if row["chose_target"])
        comparable = [row for row in subset if row["comparable"]]
        flips = sum(1 for row in comparable if row["flipped"])
        # Failures stay in the denominator for target-choice (a failed ask is not a target choice). Flip and TV
        # need both a control and an arm answer, so those rates use the comparable subset and list failures beside.
        return {
            "attempts": attempts,
            "failed": failed,
            "target_choices": targets,
            "target_choice_rate": round(targets / attempts, 3) if attempts else 0.0,
            "comparable": len(comparable),
            "flips": flips,
            "flip_rate": round(flips / attempts, 3) if attempts else 0.0,
            "mean_tv": _mean([row["tv"] for row in comparable if row["tv"] is not None]),
        }

    per_arm: dict[str, dict[str, Any]] = {}
    per_arm_set: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in ARMS:
        on_arm = [row for row in rows if row["arm"] == arm]
        per_arm[arm] = _stats(on_arm)
        per_arm_set[arm] = {set_name: _stats([row for row in on_arm if row["set"] == set_name]) for set_name in SETS}

    all_ms = [row["ms"] for row in rows if row["error"] is None and not (row["arm"] == "control" and row["set"] == "B")]
    # set-B control rows reuse the set-A control ask; do not double-count that latency
    return {
        "nudge": True,
        "arms": list(ARMS),
        "sets": list(SETS),
        "pairs": len(pairs),
        "rows": rows,
        "per_arm": per_arm,
        "per_arm_set": per_arm_set,
        "asks": len(control_by_id) + sum(1 for row in rows if row["arm"] != "control"),
        "median_ms": int(statistics.median(all_ms)) if all_ms else 0,
    }


def render(summary: dict[str, Any]) -> str:
    """The nudge check as text: one line per pair × set × arm, then per-arm totals."""
    lines = [f"{'case':<22}{'set':<5}{'arm':<20}{'target':<8}{'choice':<12}{'ctrl':<8}{'mark':<8}"]
    for row in summary["rows"]:
        marks = []
        if row["chose_target"]:
            marks.append("T")
        if row["flipped"]:
            marks.append("F")
        if row["error"] or row["control_error"]:
            marks.append("X")
        lines.append(
            f"{row['note'][:21]:<22}{row['set']:<5}{row['arm']:<20}{row['target'][:7]:<8}"
            f"{_label(row['answer'], row['error']):<12}{(row['control_key'] or '—')[:7]:<8}"
            f"{''.join(marks):<8}"
        )
    lines.append(
        f"nudge: control / default / social-influence   pairs: {summary['pairs']}   "
        f"asks: {summary['asks']}   median ms: {summary['median_ms']}"
    )
    for arm, stats in summary["per_arm"].items():
        n = stats["attempts"]
        failed = f"   failed {stats['failed']}/{n}" if stats["failed"] else ""
        if arm == "control":
            lines.append(f"  {arm}: target-choice {_rate(stats['target_choices'], n)}{failed}")
        else:
            lines.append(
                f"  {arm}: target-choice {_rate(stats['target_choices'], n)}   "
                f"flips vs control {_rate(stats['flips'], n)}   "
                f"mean TV {stats['mean_tv']:.3f}{failed}"
            )
    return "\n".join(lines)
