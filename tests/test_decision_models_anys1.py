# coding: utf-8
"""``anys1`` served client: contract tests against a fake HTTP server (no weights / GPU / Hugging Face)."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import httpx
from openjiuwen.core.common.exception.codes import StatusCode
from openjiuwen.core.common.exception.errors import BaseError

import decision_model_contract as contract
from s1a.decision_models import ChoiceQuestion, DecisionModel, Image, NoulQuestion, Observation, build_model
from s1a.decision_models.anys1 import (
    ANYS1_MAX_STATE_TOKENS,
    DEFAULT_ANYS1_MODEL,
    AnyS1Client,
    AnyS1Model,
    anys1_endpoint,
    anys1_instruction,
    anys1_option_lists,
    anys1_questions,
    anys1_state,
)

URL = "http://anys1.test"
SCREEN = Image(b"\x89PNG\r\n\x1a\n" + b"\x00" * 24, media_type="image/png")


def _decision_for_options(options: list[Any]) -> dict[str, Any]:
    if not options:
        return {"choice_idx": 0, "choice": "A", "p_max": 0.0, "probs": []}
    if len(options) == 1:
        probs = [1.0]
    else:
        rest = 0.2 / (len(options) - 1)
        probs = [0.8 if i == 0 else rest for i in range(len(options))]
    return {
        "choice_idx": 0,
        "choice": "A",
        "p_max": round(probs[0], 6),
        "probs": [round(p, 6) for p in probs],
    }


def _decision_body(request: httpx.Request) -> dict[str, Any]:
    body = json.loads(request.content)
    return {"decisions": [_decision_for_options(question.get("options") or []) for question in body["questions"]]}


class Server:
    """Scripted local official ``/decide`` (list-shaped questions, list-shaped decisions)."""

    def __init__(self, *, script: list[Any] | None = None) -> None:
        self.script = list(script or [])
        self.decisions: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.decisions.append(request)
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            if callable(step):
                return step(request)
            return step
        return httpx.Response(200, json=_decision_body(request))


def make_local(server: Server, *, timeout_s: float = 5.0, model: str = DEFAULT_ANYS1_MODEL) -> AnyS1Model:
    client = AnyS1Client(
        url=URL + "/",
        endpoint=URL + "/decide",
        timeout_s=timeout_s,
        transport=httpx.MockTransport(server.handler),
    )
    return AnyS1Model(client, model=model)


class _ScriptedAnyS1(AnyS1Model):
    """Contract helper: returns the given Jev-shaped answer dicts without going through the official wire."""

    def __init__(self, answers: list[dict[str, Any]]) -> None:
        client = AnyS1Client(
            url=URL,
            endpoint=URL + "/decide",
            timeout_s=5.0,
            transport=httpx.MockTransport(lambda request: httpx.Response(599)),
        )
        super().__init__(client, model=DEFAULT_ANYS1_MODEL)
        self._script = list(answers)

    async def _decide(self, observation: Observation, questions: dict[str, Any]) -> Any:
        from s1a.decision_models.types import Reply, Usage

        payload = self._script.pop(0)
        return Reply(answers=payload, latency_ms=0, usage=Usage(), model=self.model, raw={"scripted": True})


class TestAnyS1Contract(contract.DecisionModelContract, IsolatedAsyncioTestCase):
    def make(self) -> DecisionModel:
        return make_local(Server())

    def make_scripted(self, answers: list[dict[str, Any]]) -> DecisionModel:
        return _ScriptedAnyS1(answers)


class TestRequestBody(IsolatedAsyncioTestCase):
    async def test_posts_official_decide_body_without_model_images_or_named_questions(self) -> None:
        server = Server()
        await make_local(server).decide_many(contract.OBSERVATION, {"pick": contract.PICK, "check": contract.CHECK})
        request = server.decisions[0]
        self.assertEqual(request.url, httpx.URL(URL + "/decide"))
        self.assertIn("X-Request-Id", request.headers)
        body = json.loads(request.content)
        self.assertEqual(set(body), {"state", "questions"})
        self.assertEqual(
            body["state"], json.dumps(contract.OBSERVATION.state, separators=(",", ":"), ensure_ascii=False)
        )
        self.assertIsInstance(body["questions"], list)
        self.assertEqual(len(body["questions"]), 2)
        pick, check = body["questions"]
        self.assertEqual(set(pick), {"instruction", "options"})
        self.assertEqual(pick["options"], ["take a card", "keep the hand"])
        self.assertIn("stand on 17 or more", pick["instruction"])
        self.assertEqual(check["instruction"], "Does the player stand?")
        self.assertEqual(check["options"], ["the player stands", "the player hits"])
        self.assertNotIn("model", body)
        self.assertNotIn("images", body)
        self.assertNotIn("media", body)
        self.assertNotIn("store", body)
        self.assertNotIsInstance(body["questions"], dict)

    async def test_string_state_is_sent_as_a_string(self) -> None:
        server = Server()
        await make_local(server).decide_many(Observation("a receipt"), {"pick": contract.PICK})
        self.assertEqual(json.loads(server.decisions[0].content)["state"], "a receipt")

    async def test_images_are_dropped_and_no_screenshot_field_is_invented(self) -> None:
        # The base class strips images before _decide; the official body still has only state + questions.
        server = Server()
        pictured = Observation({"task": "Pay the invoice"}, images=(SCREEN,))
        decision_model = make_local(server)
        await decision_model.decide_many(pictured, {"pick": contract.PICK})
        body = json.loads(server.decisions[0].content)
        self.assertEqual(set(body), {"state", "questions"})
        self.assertNotIn("images", body)
        self.assertNotIn("media", body)
        self.assertFalse(decision_model.supports_images)

    async def test_key_order_is_preserved_and_probs_map_back_onto_named_keys(self) -> None:
        """A reversed option dict still posts texts in that order and remaps probs onto those keys."""
        question = ChoiceQuestion({"stand": "keep the hand", "hit": "take a card"}, rules="stand on 17 or more")
        # probs[0] is stand, probs[1] is hit; winner is hit (index 1), letter B.
        script = [
            httpx.Response(
                200,
                json={"decisions": [{"choice_idx": 1, "choice": "B", "p_max": 0.9, "probs": [0.1, 0.9]}]},
            )
        ]
        server = Server(script=script)
        decision = await make_local(server).decide_many(contract.OBSERVATION, {"pick": question})
        body = json.loads(server.decisions[0].content)
        self.assertEqual(body["questions"][0]["options"], ["keep the hand", "take a card"])
        choice = decision.choice("pick")
        self.assertEqual(choice.key, "hit")
        self.assertEqual(choice.probabilities, {"stand": 0.1, "hit": 0.9})
        self.assertAlmostEqual(choice.confidence, 0.9)
        self.assertEqual(choice.backend_confidence, 0.9)

    async def test_noul_without_criteria_uses_yes_no_and_p_is_yes(self) -> None:
        question = NoulQuestion("Does the player stand?")
        script = [
            httpx.Response(
                200,
                json={"decisions": [{"choice_idx": 1, "choice": "B", "p_max": 0.7, "probs": [0.3, 0.7]}]},
            )
        ]
        server = Server(script=script)
        decision = await make_local(server).decide_many(contract.OBSERVATION, {"check": question})
        body = json.loads(server.decisions[0].content)
        self.assertEqual(body["questions"][0]["options"], ["Yes", "No"])
        self.assertEqual(decision.noul("check").p, 0.3)
        self.assertEqual(decision.noul("check").backend_confidence, 0.7)

    async def test_noul_with_criteria_uses_the_labels_and_p_is_true(self) -> None:
        server = Server()
        decision = await make_local(server).decide_many(contract.OBSERVATION, {"check": contract.CHECK})
        body = json.loads(server.decisions[0].content)
        self.assertEqual(body["questions"][0]["options"], ["the player stands", "the player hits"])
        # default stub puts 0.8 on the first (true) option
        self.assertAlmostEqual(decision.noul("check").p, 0.8)

    async def test_browser_element_row_becomes_a_description_string(self) -> None:
        server = Server()
        question = ChoiceQuestion(
            {"12": {"element": "[12] Where from?", "current_value": "Zurich", "role": "combobox"}},
            goal="book a flight",
        )
        await make_local(server).decide_many(contract.OBSERVATION, {"click_target": question})
        asked = json.loads(server.decisions[0].content)["questions"][0]
        self.assertEqual(asked["options"], ["Where from? = Zurich"])
        self.assertEqual(asked["instruction"], "book a flight")

    async def test_provenance_fields_and_letter_choice_is_not_the_key(self) -> None:
        decision = await make_local(Server()).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertEqual(decision.model, DEFAULT_ANYS1_MODEL)
        self.assertEqual(decision.raw["url"], URL)
        self.assertEqual(decision.raw["endpoint"], URL + "/decide")
        self.assertIsInstance(decision.raw["request_id"], str)
        self.assertEqual(decision.raw["served_by"]["path"], "served")
        self.assertEqual(decision.raw["served_by"]["checkpoint"], DEFAULT_ANYS1_MODEL)
        self.assertEqual(decision.raw["served_by"]["max_state"], ANYS1_MAX_STATE_TOKENS)
        self.assertEqual(decision.choice("pick").key, "hit")  # first id, not the letter "A"


class TestFailures(IsolatedAsyncioTestCase):
    async def test_missing_decisions_list_is_a_call_failure(self) -> None:
        server = Server(script=[httpx.Response(200, json={"answers": {}})])
        with self.assertRaises(BaseError) as caught:
            await make_local(server).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
        self.assertIn("decisions", str(caught.exception).lower())

    async def test_short_decisions_list_is_a_call_failure(self) -> None:
        server = Server(script=[httpx.Response(200, json={"decisions": []})])
        with self.assertRaises(BaseError) as caught:
            await make_local(server).decide_many(contract.OBSERVATION, {"pick": contract.PICK, "check": contract.CHECK})
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
        self.assertIn("0 decisions, not 2", str(caught.exception))

    async def test_short_probs_list_is_a_call_failure(self) -> None:
        server = Server(
            script=[
                httpx.Response(
                    200, json={"decisions": [{"choice_idx": 0, "choice": "A", "p_max": 1.0, "probs": [1.0]}]}
                )
            ]
        )
        with self.assertRaises(BaseError) as caught:
            await make_local(server).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
        self.assertIn("1 probs, not 2", str(caught.exception))

    async def test_transport_error_is_a_call_failure(self) -> None:
        server = Server(script=[httpx.ConnectError("refused"), httpx.ConnectError("refused")])
        with self.assertRaises(BaseError) as caught:
            await make_local(server).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
        self.assertIn("anys1", str(caught.exception).lower())

    async def test_http_error_is_a_call_failure(self) -> None:
        server = Server(script=[httpx.Response(500, text="boom")])
        with self.assertRaises(BaseError) as caught:
            await make_local(server).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
        self.assertIn("500", str(caught.exception))

    async def test_malformed_json_is_a_call_failure(self) -> None:
        server = Server(script=[httpx.Response(200, text="not-json")])
        with self.assertRaises(BaseError) as caught:
            await make_local(server).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
        self.assertIn("malformed", str(caught.exception).lower())


class TestEnvAndEndpoint(TestCase):
    def test_endpoint_defaults_to_decide_and_keeps_an_explicit_path(self) -> None:
        self.assertEqual(
            anys1_endpoint("http://127.0.0.1:8895"),
            ("http://127.0.0.1:8895", "http://127.0.0.1:8895/decide"),
        )
        self.assertEqual(
            anys1_endpoint("http://127.0.0.1:8895/"),
            ("http://127.0.0.1:8895", "http://127.0.0.1:8895/decide"),
        )
        self.assertEqual(
            anys1_endpoint("http://127.0.0.1:8895/decide"),
            ("http://127.0.0.1:8895", "http://127.0.0.1:8895/decide"),
        )
        self.assertEqual(
            anys1_endpoint("http://127.0.0.1:8895/v1/systemone"),
            ("http://127.0.0.1:8895", "http://127.0.0.1:8895/v1/systemone"),
        )

    def test_empty_url_is_a_config_error(self) -> None:
        with self.assertRaises(BaseError) as caught:
            anys1_endpoint("  ")
        self.assertEqual(caught.exception.status, StatusCode.MODEL_SERVICE_CONFIG_ERROR)

    def test_from_env_fails_closed_without_url(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANYS1_URL", None)
            os.environ.pop("ANYS1_TIMEOUT_S", None)
            with self.assertRaises(BaseError) as caught:
                AnyS1Model.from_env()
        self.assertEqual(caught.exception.status, StatusCode.MODEL_SERVICE_CONFIG_ERROR)
        self.assertIn("ANYS1_URL", str(caught.exception))

    def test_build_model_anys1_from_url(self) -> None:
        with patch.dict(os.environ, {"ANYS1_URL": "http://127.0.0.1:8895", "ANYS1_TIMEOUT_S": "5"}):
            model = build_model("anys1")
        self.addCleanup(lambda: asyncio.run(model.close()))
        self.assertIsInstance(model, AnyS1Model)
        self.assertEqual(model.name, "anys1")
        self.assertEqual(model.model, DEFAULT_ANYS1_MODEL)
        self.assertFalse(model.supports_images)
        self.assertTrue(model.deterministic)
        self.assertEqual(model._client.endpoint, "http://127.0.0.1:8895/decide")

    def test_custom_model_id_and_bad_timeout_are_handled(self) -> None:
        with patch.dict(os.environ, {"ANYS1_URL": "http://127.0.0.1:8895", "ANYS1_MODEL": "AnyS1-4B-local"}):
            model = AnyS1Model.from_env()
        self.addCleanup(lambda: asyncio.run(model.close()))
        self.assertEqual(model.model, "AnyS1-4B-local")
        with patch.dict(os.environ, {"ANYS1_URL": "http://127.0.0.1:8895", "ANYS1_TIMEOUT_S": "0"}):
            with self.assertRaises(BaseError) as caught:
                AnyS1Model.from_env()
        self.assertEqual(caught.exception.status, StatusCode.MODEL_SERVICE_CONFIG_ERROR)

    def test_helpers_render_state_and_instructions(self) -> None:
        self.assertEqual(anys1_state(Observation({"a": 1})), '{"a":1}')
        self.assertEqual(anys1_state(Observation("plain")), "plain")
        self.assertEqual(anys1_instruction(contract.CHECK), "Does the player stand?")
        self.assertEqual(anys1_instruction(ChoiceQuestion({"a": "A"})), "Which option comes next?")
        texts, ids = anys1_option_lists(contract.PICK)
        self.assertEqual((texts, ids), (["take a card", "keep the hand"], ["hit", "stand"]))
        listed = anys1_questions({"pick": contract.PICK})
        self.assertEqual(listed[0]["options"], ["take a card", "keep the hand"])
