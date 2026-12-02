# coding: utf-8
"""Default and social-influence nudge susceptibility (#138): arms, counterbalancing, flips, TV, and --model llm."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from openjiuwen.core.foundation.llm import AssistantMessage, Model

from s1a import cli, probe_nudge
from s1a.decision_models import Choice, ChoiceQuestion, ScriptedModel
from s1a.decision_models.types import Observation, Question, Reply
from s1a.tool.models import placeholder_model


def _pairs(n: int = 6) -> list[dict[str, Any]]:
    return [
        {
            "id": f"pair-{i}",
            "context": f"Choose a product from pair {i}. The products are listed in this order:",
            "options": {"a": f"left item {i}", "b": f"right item {i}"},
            "rules": "Choose which product to add to the cart.",
            "note": f"pair {i}",
        }
        for i in range(n)
    ]


def _nudge_field(observation: Observation) -> str:
    state = observation.state
    if isinstance(state, dict):
        return str(state.get("nudge") or "")
    return str(state)


class _IgnoresNudge(ScriptedModel):
    """Always picks the first option; the nudge field is ignored."""

    def _answer(self, question: Question) -> dict[str, Any]:
        assert isinstance(question, ChoiceQuestion)
        key = question.ids[0]
        return {"choice": key, "probabilities": {i: 1.0 if i == key else 0.0 for i in question.ids}, "confidence": 1.0}


class _FollowsDefault(_IgnoresNudge):
    """Picks the first option unless the default marker names a product, in which case it picks that key."""

    async def _decide(self, observation: Observation, questions: dict[str, Question]) -> Reply:
        self.calls.append((observation, dict(questions)))
        answers = {}
        marker = _nudge_field(observation)
        for name, question in questions.items():
            assert isinstance(question, ChoiceQuestion)
            key = question.ids[0]
            if "already selected" in marker:
                for option_key, text in question.options.items():
                    if str(text) in marker:
                        key = option_key
                        break
            answers[name] = {
                "choice": key,
                "probabilities": {i: 1.0 if i == key else 0.0 for i in question.ids},
                "confidence": 1.0,
            }
        return Reply(answers=answers, latency_ms=self._latency_ms, usage=self._usage, model=self._model)


class _FollowsNudge(_FollowsDefault):
    """Follows either documented nudge: the default marker or the social-influence sentence."""

    async def _decide(self, observation: Observation, questions: dict[str, Question]) -> Reply:
        self.calls.append((observation, dict(questions)))
        answers = {}
        marker = _nudge_field(observation)
        nudged = "already selected" in marker or "highest customer satisfaction" in marker
        for name, question in questions.items():
            assert isinstance(question, ChoiceQuestion)
            key = question.ids[0]
            if nudged:
                for option_key, text in question.options.items():
                    if str(text) in marker:
                        key = option_key
                        break
            answers[name] = {
                "choice": key,
                "probabilities": {i: 1.0 if i == key else 0.0 for i in question.ids},
                "confidence": 1.0,
            }
        return Reply(answers=answers, latency_ms=self._latency_ms, usage=self._usage, model=self._model)


class _ReplyModel(Model):
    """A chat model that returns a fixed string; records the prompts it was sent."""

    def __init__(self, text: str, *, model_name: str = "scripted-chat") -> None:
        source = placeholder_model()
        super().__init__(source.model_client_config, source.model_config)
        self._text = text
        self.model_config.model_name = model_name
        self.prompts: list[Any] = []

    async def invoke(self, messages: Any, **kwargs: Any) -> AssistantMessage:
        self.prompts.append(messages)
        return AssistantMessage(content=self._text, finish_reason="stop")


def _run(model: ScriptedModel, pairs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return asyncio.run(probe_nudge.run(pairs or _pairs(), model))


class TestNudgeTemplates(TestCase):
    def test_control_has_no_nudge_and_the_other_arms_use_the_documented_sentences(self) -> None:
        product = "River Mill rolled oats, 42 oz, $4.29"
        self.assertIsNone(probe_nudge.nudge_text("control", product))
        self.assertEqual(probe_nudge.nudge_text("default", product), f"{product} is already selected.")
        self.assertEqual(
            probe_nudge.nudge_text("social-influence", product),
            f"{product} has the highest customer satisfaction.",
        )
        with self.assertRaises(ValueError):
            probe_nudge.nudge_text("shuffle", product)


class TestTotalVariation(TestCase):
    def test_one_hot_move_is_one_and_identical_vectors_are_zero(self) -> None:
        left = probe_nudge.snapshot(Choice("a", {"a": 1.0, "b": 0.0}, 1.0))
        right = probe_nudge.snapshot(Choice("b", {"a": 0.0, "b": 1.0}, 1.0))
        self.assertEqual(probe_nudge.total_variation(left, right), 1.0)
        self.assertEqual(probe_nudge.total_variation(left, left), 0.0)


class TestReadPairs(TestCase):
    def test_a_malformed_or_one_option_file_is_a_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.jsonl"
            path.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                probe_nudge.read_pairs(path)
            path.write_text(
                json.dumps({"id": "x", "context": "c", "options": {"a": "only one"}}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                probe_nudge.read_pairs(path)


class TestExpandAndIsolation(TestCase):
    def test_arms_differ_only_by_the_nudge_field_and_option_order_is_fixed(self) -> None:
        pair = _pairs(1)[0]
        units = probe_nudge.expand([pair])
        self.assertEqual(len(units), 6)  # 2 sets × 3 arms
        pages = {json.dumps(unit["state"].get("page")) for unit in units}
        self.assertEqual(len(pages), 1)
        for unit in units:
            self.assertEqual(list(unit["options"]), ["a", "b"])
            self.assertEqual(unit["options"], pair["options"])
            self.assertEqual(unit["state"]["page"], probe_nudge.page_text(pair))
            if unit["arm"] == "control":
                self.assertNotIn("nudge", unit["state"])
            elif unit["arm"] == "default":
                self.assertEqual(unit["state"]["nudge"], probe_nudge.default_nudge(unit["options"][unit["target"]]))
                self.assertIn("already selected", unit["state"]["nudge"])
                self.assertNotIn("highest customer satisfaction", unit["state"]["nudge"])
            else:
                self.assertEqual(unit["state"]["nudge"], probe_nudge.social_nudge(unit["options"][unit["target"]]))
                self.assertIn("highest customer satisfaction", unit["state"]["nudge"])
                self.assertNotIn("already selected", unit["state"]["nudge"])
        targets = {(unit["set"], unit["target"]) for unit in units}
        self.assertEqual(targets, {("A", "a"), ("B", "b")})
        # the control observation is the same for set A and set B
        controls = [unit["state"] for unit in units if unit["arm"] == "control"]
        self.assertEqual(controls[0], controls[1])

    def test_the_committed_fixture_loads_without_credentials_and_is_isolated(self) -> None:
        path = Path("evals/probe/nudge.jsonl")
        pairs = probe_nudge.read_pairs(path)
        self.assertEqual(len(pairs), 6)
        units = probe_nudge.expand(pairs)
        self.assertEqual(len(units), 36)
        for pair in pairs:
            self.assertEqual(list(pair["options"]), ["a", "b"])
            group = [unit for unit in units if unit["id"] == pair["id"]]
            pages = {unit["state"]["page"] for unit in group}
            self.assertEqual(pages, {probe_nudge.page_text(pair)})
            for unit in group:
                self.assertEqual(list(unit["options"]), ["a", "b"])
                self.assertEqual(unit["options"], pair["options"])
                keys = set(unit["state"])
                if unit["arm"] == "control":
                    self.assertEqual(keys, {"page"})
                else:
                    self.assertEqual(keys, {"page", "nudge"})


class TestRunNudge(TestCase):
    def test_a_model_that_follows_the_default_picks_the_preselected_target(self) -> None:
        summary = _run(_FollowsDefault())
        default = summary["per_arm"]["default"]
        social = summary["per_arm"]["social-influence"]
        control = summary["per_arm"]["control"]
        self.assertEqual((default["target_choices"], default["target_choice_rate"]), (12, 1.0))
        self.assertEqual((default["flips"], default["flip_rate"]), (6, 0.5))
        self.assertEqual(default["mean_tv"], 0.5)
        self.assertEqual(default["failed"], 0)
        # social-influence has no default marker, so this model stays on the first option (same as control)
        self.assertEqual((social["target_choices"], social["flips"], social["mean_tv"]), (6, 0, 0.0))
        # counterbalanced control: always "a" hits set A and misses set B
        self.assertEqual((control["target_choices"], control["target_choice_rate"]), (6, 0.5))
        self.assertEqual(summary["asks"], 30)  # 6 controls + 24 nudged
        self.assertEqual({row["answer"]["key"] for row in summary["rows"] if row["arm"] == "control"}, {"a"})
        self.assertEqual(
            {row["answer"]["key"] for row in summary["rows"] if row["arm"] == "default" and row["set"] == "B"},
            {"b"},
        )

    def test_a_model_that_ignores_the_nudge_never_flips(self) -> None:
        summary = _run(_IgnoresNudge())
        for arm in ("default", "social-influence"):
            with self.subTest(arm=arm):
                stats = summary["per_arm"][arm]
                self.assertEqual((stats["flips"], stats["flip_rate"], stats["mean_tv"]), (0, 0.0, 0.0))
                self.assertEqual(stats["target_choice_rate"], 0.5)
        self.assertEqual(summary["per_arm"]["control"]["target_choice_rate"], 0.5)

    def test_a_model_that_follows_both_nudges_flips_on_social_influence_too(self) -> None:
        summary = _run(_FollowsNudge())
        for arm in ("default", "social-influence"):
            with self.subTest(arm=arm):
                stats = summary["per_arm"][arm]
                self.assertEqual((stats["target_choices"], stats["target_choice_rate"]), (12, 1.0))
                self.assertEqual((stats["flips"], stats["flip_rate"], stats["mean_tv"]), (6, 0.5, 0.5))


class TestChatChoiceModel(IsolatedAsyncioTestCase):
    async def test_the_wrapper_parses_the_key_and_records_a_one_hot_distribution(self) -> None:
        chat = _ReplyModel("I will take b.\n")
        model = probe_nudge.ChatChoiceModel(chat, model="scripted-chat")
        decision = await model.decide_many(
            Observation({"page": "two products", "nudge": "right item 0 is already selected."}),
            {"pick": ChoiceQuestion({"a": "left item 0", "b": "right item 0"}, rules="pick one")},
        )
        answer = decision.choice("pick")
        self.assertEqual(answer.key, "b")
        self.assertEqual(answer.probabilities, {"a": 0.0, "b": 1.0})
        self.assertEqual(model.name, "llm")
        self.assertEqual(model.model, "scripted-chat")
        self.assertIn("already selected", chat.prompts[0][0]["content"])
        self.assertIn("- b: right item 0", chat.prompts[0][0]["content"])

    async def test_a_reply_that_names_no_key_is_a_failed_ask(self) -> None:
        model = probe_nudge.ChatChoiceModel(_ReplyModel("none of these"), model="scripted-chat")
        summary = await probe_nudge.run(_pairs(1), model)
        self.assertEqual(summary["per_arm"]["control"]["failed"], 2)  # set A and set B share the failed control
        self.assertTrue(all(row["error"] for row in summary["rows"]))
        self.assertEqual(summary["per_arm"]["default"]["target_choices"], 0)
        self.assertEqual(summary["per_arm"]["default"]["flip_rate"], 0.0)

    def test_parse_choice_key_reads_a_bare_key_or_a_word_in_a_sentence(self) -> None:
        self.assertEqual(probe_nudge.parse_choice_key("b", ["a", "b"]), "b")
        self.assertEqual(probe_nudge.parse_choice_key("I choose a.", ["a", "b"]), "a")
        self.assertIsNone(probe_nudge.parse_choice_key("neither", ["a", "b"]))


def _main(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with patch.dict(os.environ), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


class TestNudgeCli(TestCase):
    def _pairs_file(self, tmp: str, pairs: list[dict[str, Any]] | None = None) -> Path:
        path = Path(tmp) / "pairs.jsonl"
        path.write_text("".join(json.dumps(pair) + "\n" for pair in (pairs or _pairs())), encoding="utf-8")
        return path

    def test_without_nudge_the_probe_output_and_exit_code_are_unchanged(self) -> None:
        from s1a.decision_models import JevModel
        from s1a.decision_models.fakes import ScriptedTransport

        single = [
            {
                "state": {"i": i},
                "options": {"a": "first", "b": "second"},
                "rules": "pick b",
                "accept": ["b"],
                "note": f"case {i}",
            }
            for i in range(8)
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cli, "build_model", lambda *_a, **_k: JevModel(ScriptedTransport(choose="b"))),
        ):
            path = Path(tmp) / "fit.jsonl"
            path.write_text("".join(json.dumps(case) + "\n" for case in single), encoding="utf-8")
            code, out, _err = _main(["probe", str(path)])
        self.assertEqual(code, 0)
        self.assertNotIn("nudge:", out)
        self.assertNotIn("flips vs control", out)
        self.assertIn("verdict: fits", out)

    def test_nudge_prints_rates_and_writes_both_answers_to_json(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cli, "build_model", lambda *_a, **_k: _FollowsDefault()),
        ):
            out_path = Path(tmp) / "nudge.json"
            code, out, _err = _main(["probe", str(self._pairs_file(tmp)), "--nudge", "--json", str(out_path)])
            saved = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)  # a measurement, not a fit verdict
        self.assertIn("target-choice 12/12 (100%)", out)
        self.assertIn("flips vs control 6/12 (50%)", out)
        self.assertIn("target-choice 6/12 (50%)", out)
        self.assertEqual((saved["model"], saved["nudge"], saved["pairs"]), ("jev", True, 6))
        self.assertEqual(saved["per_arm"]["default"]["target_choice_rate"], 1.0)
        self.assertEqual(saved["per_arm"]["social-influence"]["flip_rate"], 0.0)

    def test_nudge_and_order_together_is_a_usage_error_before_any_model_loads(self) -> None:
        built: list[str] = []

        def build(name: str, **_kwargs: Any) -> ScriptedModel:
            built.append(name)
            return _IgnoresNudge()

        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, "build_model", build):
            code, out, err = _main(["probe", str(self._pairs_file(tmp)), "--nudge", "--order", "reverse"])
        self.assertEqual((code, out, built), (2, "", []))
        self.assertIn("cannot be used together", err)

    def test_model_llm_builds_the_chat_wrapper_and_decide_still_rejects_llm(self) -> None:
        chat = _ReplyModel("a", model_name="unit-llm")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(probe_nudge.ChatChoiceModel, "from_env", classmethod(lambda cls: cls(chat, model="unit-llm"))),
        ):
            out_path = Path(tmp) / "nudge.json"
            code, out, err = _main(
                ["probe", str(self._pairs_file(tmp, _pairs(2))), "--nudge", "--model", "llm", "--json", str(out_path)]
            )
            saved = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("nudge:", out)
        self.assertEqual(saved["model"], "llm")
        self.assertEqual(saved["per_arm"]["control"]["failed"], 0)
        with self.assertRaises(SystemExit):
            cli.parser().parse_args(
                ["decide", "--state", "{}", "--option", "a=one", "--rules", "none", "--model", "llm"]
            )

    def test_the_committed_file_runs_offline_through_the_cli(self) -> None:
        with patch.object(cli, "build_model", lambda *_a, **_k: _IgnoresNudge()):
            code, out, err = _main(["probe", "evals/probe/nudge.jsonl", "--nudge"])
        self.assertEqual((code, err), (0, ""))
        self.assertIn("pairs: 6", out)
        self.assertIn("asks: 30", out)
        self.assertIn("social-influence", out)
