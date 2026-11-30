# coding: utf-8
"""``ultrabert-jev`` adapter: prompt, recipes, load flags and noul mapping against a stubbed forward pass (no HF, no GPU)."""

from __future__ import annotations

import math
import os
from types import SimpleNamespace
from typing import Any
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from openjiuwen.core.common.exception.codes import StatusCode
from openjiuwen.core.common.exception.errors import BaseError

import decision_model_contract as contract
from s1a.decision_models import ChoiceQuestion, DecisionModel, Image, NoulQuestion, Observation, build_model
from s1a.decision_models.ultrabert_jev import (
    DEFAULT_CHECKPOINT,
    DEFAULT_RECIPE,
    MASK_TOKEN,
    NO_TOKEN,
    RECIPES,
    YES_TOKEN,
    UltraBertJevModel,
    build_prompt,
    load_encoder,
    load_kwargs,
    normalise_scores,
    raw_scores,
    resolve_checkpoint,
    resolve_device,
    resolve_recipe,
    yes_no_token_ids,
)

SCREEN = Image(b"\x89PNG\r\n\x1a\n" + b"\x00" * 24, media_type="image/png")
YES_ID, NO_ID = 10, 11


def _peaked(keys: list[str], winner: str = "") -> dict[str, Any]:
    winner = winner or keys[0]
    rest = 0.0 if len(keys) == 1 else 0.2 / (len(keys) - 1)
    probabilities = {key: (0.8 if key == winner else rest) for key in keys}
    return {"choice": winner, "probabilities": probabilities, "confidence": probabilities[winner]}


def _default_forward(prompt: str, recipe: str) -> tuple[list[float], int]:
    """A peaked first-option score; mask count must match the prompt."""
    n_masks = prompt.count(MASK_TOKEN)
    scores = [3.0] + [0.0] * (n_masks - 1) if n_masks else []
    return scores, 16


def _model(**kwargs: Any) -> UltraBertJevModel:
    kwargs.setdefault("run_forward", _default_forward)
    kwargs.setdefault("versions", {"transformers": "5.20.2", "torch": "2.9.0"})
    return UltraBertJevModel(**kwargs)


class TestUltraBertJevContract(contract.DecisionModelContract, IsolatedAsyncioTestCase):
    def make(self) -> DecisionModel:
        return _model()

    def make_scripted(self, answers: list[dict[str, Any]]) -> DecisionModel:
        return _model(script=list(answers), run_forward=None)


class TestPrompt(TestCase):
    def test_the_card_prompt_puts_one_mask_in_front_of_each_option(self) -> None:
        prompt = build_prompt(
            ["The parcel left the depot on Monday and was signed for on Wednesday."],
            "Was the parcel delivered?",
            ["Yes", "No"],
        )
        self.assertEqual(
            prompt,
            "State: The parcel left the depot on Monday and was signed for on Wednesday.\n"
            "\n"
            "Was the parcel delivered?\n"
            "Mark the correct option with yes and every other option with no.\n"
            "Options:\n"
            f"[1] {MASK_TOKEN} Yes\n"
            f"[2] {MASK_TOKEN} No",
        )
        self.assertEqual(prompt.count(MASK_TOKEN), 2)
        self.assertIn("State: ", prompt)
        self.assertTrue(prompt.startswith("State: "))

    def test_several_passages_are_each_followed_by_a_blank_line(self) -> None:
        prompt = build_prompt(["first", "second"], "Q?", ["A", "B", "C"])
        self.assertTrue(prompt.startswith("State: first\n\nsecond\n\nQ?\n"))
        self.assertEqual(prompt.count(MASK_TOKEN), 3)
        self.assertIn(f"[3] {MASK_TOKEN} C", prompt)


class TestRecipes(TestCase):
    def test_sigmoid_norm_is_sigmoid_then_divide_by_the_sum(self) -> None:
        scores = [0.0, 2.0, -2.0]
        expected = [1 / (1 + math.exp(-s)) for s in scores]
        total = sum(expected)
        expected = [value / total for value in expected]
        got = normalise_scores(scores, "sigmoid-norm")
        self.assertEqual(len(got), 3)
        self.assertAlmostEqual(sum(got), 1.0, places=12)
        for left, right in zip(got, expected, strict=True):
            self.assertAlmostEqual(left, right, places=12)

    def test_softmax_recipes_are_softmax_over_s(self) -> None:
        scores = [1.0, 2.0, 0.0]
        peak = max(scores)
        expected = [math.exp(s - peak) for s in scores]
        total = sum(expected)
        expected = [value / total for value in expected]
        for recipe in ("softmax-yes", "softmax-yesno"):
            got = normalise_scores(scores, recipe)
            self.assertAlmostEqual(sum(got), 1.0, places=12)
            for left, right in zip(got, expected, strict=True):
                self.assertAlmostEqual(left, right, places=12)

    def test_sqrt_softplus_is_sqrt_softplus_then_divide_by_the_sum(self) -> None:
        scores = [1.0, -1.0, 0.5]

        def softplus(score: float) -> float:
            return math.log1p(math.exp(-abs(score))) + max(score, 0.0)

        expected = [math.sqrt(softplus(s)) for s in scores]
        total = sum(expected)
        expected = [value / total for value in expected]
        got = normalise_scores(scores, "sqrt-softplus")
        self.assertAlmostEqual(sum(got), 1.0, places=12)
        for left, right in zip(got, expected, strict=True):
            self.assertAlmostEqual(left, right, places=12)

    def test_softmax_yes_uses_the_yes_logit_only(self) -> None:
        # vocab rows: index YES_ID = 5, NO_ID = 1 (so yes-no would flip the ranking)
        logits = [[0.0] * 12, [0.0] * 12]
        logits[0][YES_ID] = 1.0
        logits[0][NO_ID] = 4.0
        logits[1][YES_ID] = 2.0
        logits[1][NO_ID] = 0.0
        self.assertEqual(raw_scores(logits, YES_ID, NO_ID, "softmax-yes"), [1.0, 2.0])
        self.assertEqual(raw_scores(logits, YES_ID, NO_ID, "sigmoid-norm"), [1.0 - 4.0, 2.0])
        self.assertEqual(raw_scores(logits, YES_ID, NO_ID, "softmax-yesno"), [1.0 - 4.0, 2.0])
        self.assertEqual(raw_scores(logits, YES_ID, NO_ID, "sqrt-softplus"), [1.0 - 4.0, 2.0])


class TestRecipeNormalisationOnAStub(IsolatedAsyncioTestCase):
    async def test_each_official_recipe_normalises_a_stubbed_forward_pass(self) -> None:
        scores = [0.5, -0.25]

        def run_forward(_prompt: str, _recipe: str) -> tuple[list[float], int]:
            return list(scores), 8

        question = ChoiceQuestion({"hit": "hit", "stand": "stand"})
        for recipe in RECIPES:
            model = _model(recipe=recipe, run_forward=run_forward)
            decision = await model.decide_many(contract.OBSERVATION, {"pick": question})
            expected = {
                key: value for key, value in zip(("hit", "stand"), normalise_scores(scores, recipe), strict=True)
            }
            self.assertEqual(sorted(decision.choice("pick").probabilities), ["hit", "stand"])
            self.assertAlmostEqual(sum(decision.choice("pick").probabilities.values()), 1.0, places=12)
            for key, value in expected.items():
                self.assertAlmostEqual(decision.choice("pick").probabilities[key], value, places=12)
            self.assertEqual(decision.raw["recipe"], recipe)
            self.assertEqual(decision.raw["recipe_detail"], RECIPES[recipe])
            self.assertEqual(decision.raw["checkpoint"], DEFAULT_CHECKPOINT)
            self.assertEqual(decision.raw["device"], "cpu")
            self.assertEqual(decision.raw["transformers"], "5.20.2")
            self.assertEqual(decision.raw["torch"], "2.9.0")


class TestMapping(IsolatedAsyncioTestCase):
    async def test_a_choice_question_builds_the_card_prompt_from_state_and_labels(self) -> None:
        seen: list[tuple[str, str]] = []

        def run_forward(prompt: str, recipe: str) -> tuple[list[float], int]:
            seen.append((prompt, recipe))
            return _default_forward(prompt, recipe)

        question = ChoiceQuestion(
            {"hit": "take a card", "stand": "keep the total"},
            goal="Play blackjack",
            rules="stand on 17 or more",
        )
        await _model(run_forward=run_forward).decide_many(Observation("the player has 18"), {"pick": question})
        prompt, recipe = seen[0]
        self.assertEqual(recipe, DEFAULT_RECIPE)
        self.assertEqual(prompt.count(MASK_TOKEN), 2)
        self.assertIn("State: the player has 18\n\nPlay blackjack\nstand on 17 or more\n", prompt)
        self.assertIn(f"[1] {MASK_TOKEN} take a card", prompt)
        self.assertIn(f"[2] {MASK_TOKEN} keep the total", prompt)
        self.assertIn("Mark the correct option with yes and every other option with no.", prompt)

    async def test_a_dict_state_is_one_json_passage(self) -> None:
        seen: list[str] = []

        def run_forward(prompt: str, recipe: str) -> tuple[list[float], int]:
            seen.append(prompt)
            return _default_forward(prompt, recipe)

        await _model(run_forward=run_forward).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertTrue(seen[0].startswith('State: {"player_total": 18, "dealer_card": 9}\n\n'))

    async def test_a_browser_element_row_becomes_its_label(self) -> None:
        seen: list[str] = []

        def run_forward(prompt: str, recipe: str) -> tuple[list[float], int]:
            seen.append(prompt)
            return _default_forward(prompt, recipe)

        question = ChoiceQuestion(
            {"12": {"element": "[12] Where from?", "current_value": "Zurich", "role": "combobox"}},
            goal="book a flight",
        )
        await _model(run_forward=run_forward).decide_many(contract.OBSERVATION, {"click_target": question})
        self.assertIn(f"[1] {MASK_TOKEN} Where from? = Zurich", seen[0])
        self.assertIn("book a flight", seen[0])

    async def test_noul_with_criteria_uses_those_labels_and_the_true_probability(self) -> None:
        def run_forward(prompt: str, recipe: str) -> tuple[list[float], int]:
            self.assertIn(f"[1] {MASK_TOKEN} the player stands", prompt)
            self.assertIn(f"[2] {MASK_TOKEN} the player hits", prompt)
            self.assertIn("Does the player stand?", prompt)
            return [2.0, 0.0], 12

        decision = await _model(run_forward=run_forward).decide_many(contract.OBSERVATION, {"check": contract.CHECK})
        expected = normalise_scores([2.0, 0.0], DEFAULT_RECIPE)[0]
        self.assertAlmostEqual(decision.noul("check").p, expected, places=12)

    async def test_noul_without_criteria_uses_yes_and_no(self) -> None:
        def run_forward(prompt: str, recipe: str) -> tuple[list[float], int]:
            self.assertIn(f"[1] {MASK_TOKEN} Yes", prompt)
            self.assertIn(f"[2] {MASK_TOKEN} No", prompt)
            return [0.0, 2.0], 12

        decision = await _model(run_forward=run_forward).decide_many(
            contract.OBSERVATION, {"check": NoulQuestion("Is this safe?")}
        )
        expected = normalise_scores([0.0, 2.0], DEFAULT_RECIPE)[0]
        self.assertAlmostEqual(decision.noul("check").p, expected, places=12)

    async def test_images_are_dropped_and_never_sent(self) -> None:
        seen: list[str] = []

        def run_forward(prompt: str, recipe: str) -> tuple[list[float], int]:
            seen.append(prompt)
            return _default_forward(prompt, recipe)

        pictured = Observation({"task": "Pay the invoice"}, images=(SCREEN,))
        model = _model(run_forward=run_forward)
        with patch("s1a.decision_models.base.logger.warning") as warned:
            decision = await model.decide_many(pictured, {"pick": contract.PICK})
        self.assertFalse(model.supports_images)
        warned.assert_called()
        # The stub sees the text state only; nothing in the prompt is a screenshot field.
        self.assertIn("Pay the invoice", seen[0])
        self.assertNotIn("images", seen[0])
        self.assertNotIn("screenshot", seen[0].lower())
        self.assertEqual(decision.choice("pick").key, "hit")

    async def test_a_mask_count_mismatch_is_a_call_failure(self) -> None:
        def run_forward(_prompt: str, _recipe: str) -> tuple[list[float], int]:
            return [1.0], 4  # one score, two options

        with self.assertRaises(BaseError) as caught:
            await _model(run_forward=run_forward).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
        self.assertIn("score", str(caught.exception))

    async def test_a_runtime_error_is_a_call_failure(self) -> None:
        def run_forward(_prompt: str, _recipe: str) -> tuple[list[float], int]:
            raise RuntimeError("cuda")

        with self.assertRaises(BaseError) as caught:
            await _model(run_forward=run_forward).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
        self.assertIn("forward pass", str(caught.exception))


class TestCheckpointSelection(TestCase):
    def test_aliases_and_urls_resolve_to_official_repos(self) -> None:
        self.assertEqual(resolve_checkpoint(None), DEFAULT_CHECKPOINT)
        self.assertEqual(resolve_checkpoint(""), DEFAULT_CHECKPOINT)
        self.assertEqual(resolve_checkpoint("sigmoid-norm"), DEFAULT_CHECKPOINT)
        self.assertEqual(resolve_checkpoint("SOFTMAX-YES"), "Athekunal/ultrabert-jev-380m-softmax-yes")
        self.assertEqual(resolve_checkpoint("softmax-yesno"), "Athekunal/ultrabert-jev-380m-softmax-yesno")
        self.assertEqual(resolve_checkpoint("sqrt-softplus"), "Athekunal/ultrabert-jev-380m-sqrt-softplus")
        self.assertEqual(
            resolve_checkpoint("https://huggingface.co/Athekunal/ultrabert-jev-380m-softmax-yesno"),
            "Athekunal/ultrabert-jev-380m-softmax-yesno",
        )
        self.assertEqual(resolve_checkpoint("/models/ultrabert"), "/models/ultrabert")

    def test_recipe_is_inferred_from_official_ids_and_names(self) -> None:
        self.assertEqual(resolve_recipe(DEFAULT_CHECKPOINT), "sigmoid-norm")
        self.assertEqual(resolve_recipe("Athekunal/ultrabert-jev-380m-softmax-yes"), "softmax-yes")
        self.assertEqual(resolve_recipe("Athekunal/ultrabert-jev-380m-softmax-yesno"), "softmax-yesno")
        self.assertEqual(resolve_recipe("Athekunal/ultrabert-jev-380m-sqrt-softplus"), "sqrt-softplus")
        self.assertEqual(resolve_recipe("/weights/ultrabert-jev-380m-sigmoid-norm"), "sigmoid-norm")
        self.assertEqual(resolve_recipe("/weights/foo-softmax-yesno"), "softmax-yesno")
        self.assertEqual(resolve_recipe("/weights/foo", "sqrt-softplus"), "sqrt-softplus")
        self.assertEqual(resolve_recipe(DEFAULT_CHECKPOINT, "softmax-yes"), "softmax-yes")

    def test_a_path_without_a_recipe_requires_the_env(self) -> None:
        with self.assertRaises(BaseError) as caught:
            resolve_recipe("/models/ultrabert-local")
        self.assertEqual(caught.exception.status, StatusCode.MODEL_SERVICE_CONFIG_ERROR)
        self.assertIn("ULTRABERT_JEV_RECIPE", str(caught.exception))

    def test_a_bad_recipe_or_device_is_a_config_error(self) -> None:
        with self.assertRaises(BaseError) as caught:
            resolve_recipe(DEFAULT_CHECKPOINT, "argmax")
        self.assertEqual(caught.exception.status, StatusCode.MODEL_SERVICE_CONFIG_ERROR)
        self.assertIn("ULTRABERT_JEV_RECIPE", str(caught.exception))
        with self.assertRaises(BaseError) as caught:
            resolve_device("tpu")
        self.assertEqual(caught.exception.status, StatusCode.MODEL_SERVICE_CONFIG_ERROR)
        self.assertIn("ULTRABERT_JEV_DEVICE", str(caught.exception))
        self.assertEqual(resolve_device(None), "cpu")
        self.assertEqual(resolve_device("cuda"), "cuda")
        self.assertEqual(resolve_device("mps"), "mps")


class TestLoadFlags(TestCase):
    def test_load_kwargs_are_fp32_and_never_trust_remote_code(self) -> None:
        flags = load_kwargs("float32-sentinel")
        self.assertEqual(flags["dtype"], "float32-sentinel")
        self.assertIs(flags["trust_remote_code"], False)
        self.assertNotIn(True, flags.values())

    def test_yes_and_no_tokens_have_a_leading_space_and_must_be_one_token(self) -> None:
        self.assertEqual(YES_TOKEN, " yes")
        self.assertEqual(NO_TOKEN, " no")
        self.assertTrue(YES_TOKEN.startswith(" "))
        self.assertTrue(NO_TOKEN.startswith(" "))

        class Tok:
            def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
                self.seen = getattr(self, "seen", [])
                self.seen.append((text, add_special_tokens))
                return {"input_ids": [YES_ID] if text == YES_TOKEN else [NO_ID]}

        tok = Tok()
        self.assertEqual(yes_no_token_ids(tok), (YES_ID, NO_ID))
        self.assertEqual(tok.seen, [(YES_TOKEN, False), (NO_TOKEN, False)])

        class Split:
            def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
                return {"input_ids": [1, 2]}

        with self.assertRaises(BaseError) as caught:
            yes_no_token_ids(Split())
        self.assertEqual(caught.exception.status, StatusCode.MODEL_SERVICE_CONFIG_ERROR)
        self.assertIn(" yes", str(caught.exception))

    def test_load_encoder_passes_fp32_and_trust_remote_code_false(self) -> None:
        tokenizer_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        model_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        moved: list[str] = []

        class FakeTokenizer:
            @classmethod
            def from_pretrained(cls, *args: Any, **kwargs: Any) -> "FakeTokenizer":
                tokenizer_calls.append((args, kwargs))
                return cls()

        class FakeModel:
            @classmethod
            def from_pretrained(cls, *args: Any, **kwargs: Any) -> "FakeModel":
                model_calls.append((args, kwargs))
                return cls()

            def to(self, device: str) -> "FakeModel":
                moved.append(device)
                return self

            def eval(self) -> "FakeModel":
                return self

        fake_torch = SimpleNamespace(float32="fp32")
        fake_transformers = SimpleNamespace(AutoTokenizer=FakeTokenizer, AutoModelForMaskedLM=FakeModel)
        with patch.dict("sys.modules", {"torch": fake_torch, "transformers": fake_transformers}):
            tokenizer, encoder = load_encoder(DEFAULT_CHECKPOINT, "cpu")
        self.assertIsInstance(tokenizer, FakeTokenizer)
        self.assertIsInstance(encoder, FakeModel)
        self.assertEqual(tokenizer_calls[0][0], (DEFAULT_CHECKPOINT,))
        self.assertIs(tokenizer_calls[0][1]["trust_remote_code"], False)
        self.assertEqual(model_calls[0][0], (DEFAULT_CHECKPOINT,))
        self.assertEqual(model_calls[0][1]["dtype"], "fp32")
        self.assertIs(model_calls[0][1]["trust_remote_code"], False)
        self.assertIsNot(model_calls[0][1].get("trust_remote_code"), True)
        self.assertEqual(moved, ["cpu"])

    def test_missing_extra_is_a_config_error_naming_the_extra(self) -> None:
        import sys

        with patch.dict(sys.modules, {"torch": None, "transformers": None}):
            with self.assertRaises(BaseError) as caught:
                load_encoder(DEFAULT_CHECKPOINT, "cpu")
        self.assertEqual(caught.exception.status, StatusCode.MODEL_SERVICE_CONFIG_ERROR)
        self.assertIn("ultrabert-jev", str(caught.exception))
        self.assertIn("uv sync --extra ultrabert-jev", str(caught.exception))


class TestFromEnv(TestCase):
    def test_env_selects_the_checkpoint_recipe_and_device(self) -> None:
        loaded: list[tuple[str, str]] = []

        def fake_load(checkpoint: str, device: str) -> tuple[object, object]:
            loaded.append((checkpoint, device))
            return object(), object()

        env = {
            "ULTRABERT_JEV_MODEL": "softmax-yesno",
            "ULTRABERT_JEV_DEVICE": "cpu",
        }
        with (
            patch.dict(os.environ, env, clear=False),
            patch("s1a.decision_models.ultrabert_jev.load_encoder", fake_load),
        ):
            os.environ.pop("ULTRABERT_JEV_RECIPE", None)
            model = build_model("ultrabert-jev")
        self.assertIsInstance(model, UltraBertJevModel)
        self.assertEqual(model.name, "ultrabert-jev")
        self.assertEqual(model.model, "Athekunal/ultrabert-jev-380m-softmax-yesno")
        self.assertEqual(model.recipe, "softmax-yesno")
        self.assertFalse(model.supports_images)
        self.assertTrue(model.deterministic)
        self.assertEqual(loaded, [("Athekunal/ultrabert-jev-380m-softmax-yesno", "cpu")])

    def test_a_local_path_uses_the_recipe_env(self) -> None:
        def fake_load(checkpoint: str, device: str) -> tuple[object, object]:
            return object(), object()

        env = {
            "ULTRABERT_JEV_MODEL": "/models/ultrabert-local",
            "ULTRABERT_JEV_RECIPE": "sigmoid-norm",
            "ULTRABERT_JEV_DEVICE": "mps",
        }
        with (
            patch.dict(os.environ, env),
            patch("s1a.decision_models.ultrabert_jev.load_encoder", fake_load),
        ):
            model = UltraBertJevModel.from_env()
        self.assertEqual(model.model, "/models/ultrabert-local")
        self.assertEqual(model.recipe, "sigmoid-norm")
        self.assertEqual(model._device, "mps")

    def test_default_env_loads_sigmoid_norm_on_cpu(self) -> None:
        def fake_load(checkpoint: str, device: str) -> tuple[object, object]:
            self.assertEqual(checkpoint, DEFAULT_CHECKPOINT)
            self.assertEqual(device, "cpu")
            return object(), object()

        with (
            patch.dict(os.environ, {}, clear=False),
            patch("s1a.decision_models.ultrabert_jev.load_encoder", fake_load),
        ):
            os.environ.pop("ULTRABERT_JEV_MODEL", None)
            os.environ.pop("ULTRABERT_JEV_RECIPE", None)
            os.environ.pop("ULTRABERT_JEV_DEVICE", None)
            model = UltraBertJevModel.from_env()
        self.assertEqual(model.model, DEFAULT_CHECKPOINT)
        self.assertEqual(model.recipe, "sigmoid-norm")
