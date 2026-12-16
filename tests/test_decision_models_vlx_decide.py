# coding: utf-8
"""``vlx-decide`` served client: contract tests against a fake HTTP server (no weights / GPU / Hugging Face)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
from typing import Any
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import httpx
from openjiuwen.core.common.exception.codes import StatusCode
from openjiuwen.core.common.exception.errors import BaseError

import decision_model_contract as contract
from s1a.decision_models import Choice, ChoiceQuestion, DecisionModel, Image, Noul, Observation, build_model
from s1a.decision_models.vlx_decide import (
    DEFAULT_VLX_DECIDE_MODEL,
    VLX_MAX_IMAGE_BYTES,
    VLXDecideClient,
    VLXDecideModel,
    vlx_decide_body,
    vlx_decide_endpoint,
    vlx_decide_image,
)

URL = "http://vlx.test"
SCREEN = Image(b"\x89PNG\r\n\x1a\n" + b"\x00" * 24, media_type="image/png")
SCREEN2 = Image(b"\xff\xd8\xff" + b"\x01" * 20, media_type="image/jpeg")
PICTURED = Observation({"task": "Pay the invoice"}, images=(SCREEN,))


def _entropy_confidence(values: list[float]) -> float:
    if len(values) < 2:
        return 1.0
    entropy = -sum(p * math.log(p) for p in values if p > 0)
    return max(0.0, min(1.0, 1.0 - entropy / math.log(len(values))))


def _choice_answer(question: dict[str, Any]) -> dict[str, Any]:
    keys = list(question["criteria"])
    rest = 0.2 / max(1, len(keys) - 1)
    probabilities = {key: (0.8 if i == 0 else rest) for i, key in enumerate(keys)} if len(keys) > 1 else {keys[0]: 1.0}
    return {
        "type": "choice",
        "choice": keys[0],
        "probabilities": probabilities,
        "confidence": _entropy_confidence(list(probabilities.values())),
    }


def _noul_answer(_question: dict[str, Any]) -> dict[str, Any]:
    return {"type": "noul", "noul": 0.65}  # the server's noul answer carries no confidence


class Server:
    """Scripted stand-in for the official ``vlx_decide_server.py`` (``/v1/systemone`` + ``/health``)."""

    def __init__(self, *, health: Any = None, script: list[Any] | None = None) -> None:
        self.health = health if health is not None else {"status": "ready", "model": "VLX-Decide-1.0-27B", "arch": "x"}
        self.script = list(script or [])
        self.decisions: list[httpx.Request] = []
        self.health_calls = 0

    def answer(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        answers = {
            name: _noul_answer(q) if q["type"] == "noul" else _choice_answer(q) for name, q in body["questions"].items()
        }
        return httpx.Response(
            200, json={"model": "VLX-Decide-1.0-27B", "answers": answers, "usage": {"latency_ms": 12.3}}
        )

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            self.health_calls += 1
            if isinstance(self.health, Exception):
                raise self.health
            if isinstance(self.health, httpx.Response):
                return self.health
            return httpx.Response(200, json=self.health)
        self.decisions.append(request)
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            if callable(step):
                return step(request)
            return step
        return self.answer(request)


def make_local(server: Server, *, timeout_s: float = 5.0, model: str = DEFAULT_VLX_DECIDE_MODEL) -> VLXDecideModel:
    client = VLXDecideClient(
        url=URL + "/",
        endpoint=URL + "/v1/systemone",
        timeout_s=timeout_s,
        transport=httpx.MockTransport(server.handler),
    )
    return VLXDecideModel(client, model=model)


class _ScriptedVLX(VLXDecideModel):
    """Contract helper: returns the given answer dicts without going through the wire."""

    def __init__(self, answers: list[dict[str, Any]]) -> None:
        client = VLXDecideClient(
            url=URL,
            endpoint=URL + "/v1/systemone",
            timeout_s=5.0,
            transport=httpx.MockTransport(lambda request: httpx.Response(599)),
        )
        super().__init__(client, model=DEFAULT_VLX_DECIDE_MODEL)
        self._script = list(answers)

    async def _decide(self, observation: Observation, questions: dict[str, Any]) -> Any:
        from s1a.decision_models.types import Reply, Usage

        return Reply(answers=self._script.pop(0), latency_ms=0, usage=Usage(), model=self.model, raw={"scripted": True})


class TestVLXDecideContract(contract.DecisionModelContract, IsolatedAsyncioTestCase):
    def make(self) -> DecisionModel:
        return make_local(Server())

    def make_scripted(self, answers: list[dict[str, Any]]) -> DecisionModel:
        return _ScriptedVLX(answers)


class TestRequestBody(IsolatedAsyncioTestCase):
    async def test_text_request_is_named_systemone_without_images(self) -> None:
        server = Server()
        await make_local(server).decide_many(contract.OBSERVATION, {"pick": contract.PICK, "check": contract.CHECK})
        request = server.decisions[0]
        self.assertEqual(request.url, httpx.URL(URL + "/v1/systemone"))
        self.assertIn("X-Request-Id", request.headers)
        body = json.loads(request.content)
        self.assertEqual(set(body), {"state", "questions"})
        self.assertEqual(body["state"], contract.OBSERVATION.state)
        self.assertEqual(list(body["questions"]), ["pick", "check"])
        pick, check = body["questions"]["pick"], body["questions"]["check"]
        self.assertEqual(pick["type"], "choice")
        self.assertEqual(pick["criteria"], dict(contract.PICK.options))
        self.assertEqual(check["type"], "noul")
        self.assertNotIn("model", body)
        self.assertNotIn("media", body)
        self.assertNotIn("videos", body)

    async def test_string_state_is_sent_as_a_string(self) -> None:
        server = Server()
        await make_local(server).decide_many(Observation("plain text"), {"pick": contract.PICK})
        self.assertEqual(json.loads(server.decisions[0].content)["state"], "plain text")

    async def test_screenshots_go_in_images_as_data_urls_without_markers(self) -> None:
        server = Server()
        pictured = Observation({"task": "Pay the invoice"}, images=(SCREEN, SCREEN2))
        await make_local(server).decide_many(pictured, {"pick": contract.PICK})
        body = json.loads(server.decisions[0].content)
        self.assertEqual(len(body["images"]), 2)
        self.assertTrue(body["images"][0].startswith("data:image/png;base64,"))
        self.assertTrue(body["images"][1].startswith("data:image/jpeg;base64,"))
        self.assertEqual(base64.b64decode(body["images"][0].split(",", 1)[1]), SCREEN.data)
        self.assertEqual(base64.b64decode(body["images"][1].split(",", 1)[1]), SCREEN2.data)
        self.assertEqual(body["state"], {"task": "Pay the invoice"})
        dumped = json.dumps({"state": body["state"], "questions": body["questions"]})
        self.assertNotIn("<image:", dumped)
        self.assertNotIn("<|image_pad|>", dumped)
        self.assertNotIn("media", body)

    async def test_single_image_observation_keeps_the_state_unchanged(self) -> None:
        server = Server()
        await make_local(server).decide_many(PICTURED, {"pick": contract.PICK})
        body = json.loads(server.decisions[0].content)
        self.assertEqual(body["state"], {"task": "Pay the invoice"})
        self.assertEqual(len(body["images"]), 1)

    def test_image_records_keep_digest_and_size_only(self) -> None:
        data_url, record = vlx_decide_image(SCREEN, 0)
        self.assertEqual(
            record,
            {
                "index": 0,
                "sha256": hashlib.sha256(SCREEN.data).hexdigest(),
                "media_type": "image/png",
                "bytes": len(SCREEN.data),
            },
        )
        self.assertTrue(data_url.startswith("data:image/png;base64,"))

    def test_unsupported_empty_and_oversized_images_are_call_failures(self) -> None:
        for image in (
            Image(b"gif", media_type="image/gif"),
            Image(b"", media_type="image/png"),
            Image(b"\x00" * (VLX_MAX_IMAGE_BYTES + 1), media_type="image/png"),
        ):
            with self.subTest(media_type=image.media_type, size=len(image.data)):
                with self.assertRaises(BaseError) as caught:
                    vlx_decide_body(Observation("s", images=(image,)), {"pick": contract.PICK})
                self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)


class TestAnswers(IsolatedAsyncioTestCase):
    async def test_entropy_confidence_is_backend_confidence_and_contract_is_peak(self) -> None:
        decision = await make_local(Server()).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        pick = decision.answers["pick"]
        assert isinstance(pick, Choice)
        self.assertEqual(pick.key, "hit")
        self.assertAlmostEqual(pick.confidence, 0.8)
        expected = _entropy_confidence([0.8, 0.2])
        assert pick.backend_confidence is not None
        self.assertAlmostEqual(pick.backend_confidence, expected)
        self.assertNotAlmostEqual(pick.backend_confidence, pick.confidence)
        self.assertAlmostEqual(decision.raw["backend_confidence"]["pick"], expected)

    async def test_noul_maps_p_true(self) -> None:
        decision = await make_local(Server()).decide_many(contract.OBSERVATION, {"check": contract.CHECK})
        check = decision.answers["check"]
        assert isinstance(check, Noul)
        self.assertAlmostEqual(check.p, 0.65)
        self.assertAlmostEqual(check.confidence, 0.65)

    async def test_provenance_and_no_image_bytes_in_raw(self) -> None:
        server = Server()
        decision = await make_local(server).decide_many(PICTURED, {"pick": contract.PICK})
        self.assertEqual(decision.model, "VLX-Decide-1.0-27B")
        self.assertEqual(decision.raw["url"], URL)
        self.assertEqual(decision.raw["endpoint"], URL + "/v1/systemone")
        self.assertIsInstance(decision.raw["request_id"], str)
        self.assertEqual(decision.raw["served_by"]["checkpoint"], "VLX-Decide-1.0-27B")
        self.assertEqual(decision.raw["served_by"]["source"], "health")
        self.assertEqual(decision.raw["sent_images"][0]["sha256"], hashlib.sha256(SCREEN.data).hexdigest())
        self.assertEqual(decision.raw["sent_images"][0]["bytes"], len(SCREEN.data))
        self.assertNotIn(base64.b64encode(SCREEN.data).decode("ascii"), json.dumps(decision.raw))
        self.assertFalse(decision.usage.known)  # the server reports latency only
        await make_local(server).decide_many(PICTURED, {"pick": contract.PICK})
        self.assertEqual(server.health_calls, 2)  # one /health read per model instance

    async def test_unreachable_health_does_not_block_the_decision(self) -> None:
        server = Server(health=httpx.ConnectError("down"))
        decision = await make_local(server).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertEqual(decision.raw["served_by"]["source"], "configured")
        self.assertEqual(decision.raw["served_by"]["checkpoint"], DEFAULT_VLX_DECIDE_MODEL)

    async def test_per_question_errors_fail_the_decision(self) -> None:
        for error in ("invalid_question", "max_length_exceeded", "invalid_model_output"):
            with self.subTest(error=error):
                reply = httpx.Response(
                    200,
                    json={
                        "model": "VLX-Decide-1.0-2B",
                        "answers": {
                            "pick": _choice_answer({"criteria": dict(contract.PICK.options)}),
                            "check": {"type": "noul", "error": error, "message": "bad question"},
                        },
                        "usage": {"latency_ms": 1.0},
                    },
                )
                with self.assertRaises(BaseError) as caught:
                    await make_local(Server(script=[reply])).decide_many(
                        contract.OBSERVATION, {"pick": contract.PICK, "check": contract.CHECK}
                    )
                self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
                self.assertIn(error, str(caught.exception))
                self.assertIn("check", str(caught.exception))

    async def test_missing_answers_object_is_a_call_failure(self) -> None:
        for payload in ({"model": "x"}, {"answers": []}, ["answers"]):
            with self.subTest(payload=payload):
                with self.assertRaises(BaseError) as caught:
                    await make_local(Server(script=[httpx.Response(200, json=payload)])).decide_many(
                        contract.OBSERVATION, {"pick": contract.PICK}
                    )
                self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)

    async def test_missing_answer_for_one_question_is_a_call_failure(self) -> None:
        reply = httpx.Response(
            200, json={"answers": {"pick": _choice_answer({"criteria": dict(contract.PICK.options)})}}
        )
        with self.assertRaises(BaseError) as caught:
            await make_local(Server(script=[reply])).decide_many(
                contract.OBSERVATION, {"pick": contract.PICK, "check": contract.CHECK}
            )
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
        self.assertIn("check", str(caught.exception))

    async def test_malformed_json_is_a_call_failure(self) -> None:
        with self.assertRaises(BaseError) as caught:
            await make_local(Server(script=[httpx.Response(200, content=b"not json")])).decide_many(
                contract.OBSERVATION, {"pick": contract.PICK}
            )
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)

    async def test_http_400_is_a_call_failure_without_retry(self) -> None:
        server = Server(script=[httpx.Response(400, json={"error": '"questions" is a non-empty object'})])
        with self.assertRaises(BaseError) as caught:
            await make_local(server).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
        self.assertIn("400", str(caught.exception))
        self.assertEqual(len(server.decisions), 1)

    async def test_502_is_retried_once(self) -> None:
        server = Server(script=[httpx.Response(502, text="bad gateway")])
        decision = await make_local(server).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertIn("pick", decision.answers)
        self.assertEqual(len(server.decisions), 2)

    async def test_connection_refused_twice_is_a_call_failure(self) -> None:
        server = Server(script=[httpx.ConnectError("refused"), httpx.ConnectError("refused")])
        with self.assertRaises(BaseError) as caught:
            await make_local(server).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
        self.assertIn("no served VLX-Decide", str(caught.exception))


class TestConfiguration(TestCase):
    def test_endpoint_defaults_to_systemone_and_keeps_an_explicit_path(self) -> None:
        self.assertEqual(
            vlx_decide_endpoint("http://127.0.0.1:8000/"),
            ("http://127.0.0.1:8000", "http://127.0.0.1:8000/v1/systemone"),
        )
        self.assertEqual(
            vlx_decide_endpoint("http://host:8000/v1/systemone"), ("http://host:8000", "http://host:8000/v1/systemone")
        )
        with self.assertRaises(BaseError) as caught:
            vlx_decide_endpoint("   ")
        self.assertEqual(caught.exception.status, StatusCode.MODEL_SERVICE_CONFIG_ERROR)

    def test_from_env_fails_closed_without_url(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLX_DECIDE_URL", None)
            with self.assertRaises(BaseError) as caught:
                VLXDecideModel.from_env()
            os.environ["VLX_DECIDE_URL"] = "  "
            with self.assertRaises(BaseError) as caught2:
                build_model("vlx-decide")
        self.assertEqual(caught.exception.status, StatusCode.MODEL_SERVICE_CONFIG_ERROR)
        self.assertEqual(caught2.exception.status, StatusCode.MODEL_SERVICE_CONFIG_ERROR)
        self.assertIn("VLX_DECIDE_URL", str(caught.exception))

    def test_build_model_from_url(self) -> None:
        with patch.dict(os.environ, {"VLX_DECIDE_URL": "http://127.0.0.1:8000"}):
            os.environ.pop("VLX_DECIDE_MODEL", None)
            model = build_model("vlx-decide")
        self.assertIsInstance(model, VLXDecideModel)
        self.assertEqual(model.name, "vlx-decide")
        self.assertEqual(model.model, DEFAULT_VLX_DECIDE_MODEL)
        self.assertTrue(model.supports_images)
        self.assertTrue(model.deterministic)

    def test_custom_model_id_and_bad_timeouts_are_handled(self) -> None:
        with patch.dict(
            os.environ, {"VLX_DECIDE_URL": "http://127.0.0.1:8000", "VLX_DECIDE_MODEL": "VLX-Decide-1.0-27B"}
        ):
            self.assertEqual(build_model("vlx-decide").model, "VLX-Decide-1.0-27B")
        for bad in ("0", "-1", "nan", "inf", "abc"):
            with (
                self.subTest(bad=bad),
                patch.dict(os.environ, {"VLX_DECIDE_URL": "http://127.0.0.1:8000", "VLX_DECIDE_TIMEOUT_S": bad}),
            ):
                with self.assertRaises(BaseError) as caught:
                    VLXDecideModel.from_env()
                self.assertEqual(caught.exception.status, StatusCode.MODEL_SERVICE_CONFIG_ERROR)

    def test_browser_element_row_option_is_sent_as_json(self) -> None:
        question = ChoiceQuestion({"e1": {"element": "[3] Pay", "current_value": ""}, "e2": "Cancel"})
        body, records = vlx_decide_body(contract.OBSERVATION, {"pick": question})
        self.assertEqual(body["questions"]["pick"]["criteria"]["e1"], {"element": "[3] Pay", "current_value": ""})
        self.assertEqual(records, [])
        json.dumps(body)


class TestWarmAndClose(IsolatedAsyncioTestCase):
    async def test_warm_reads_health_and_close_is_idempotent(self) -> None:
        model = make_local(Server())
        await model.warm()
        await model.close()
        await model.close()

    async def test_deadline_is_bounded(self) -> None:
        async def slow(_request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(5)
            return httpx.Response(200, json={})

        server = Server(script=[slow])
        with self.assertRaises(BaseError) as caught:
            await make_local(server, timeout_s=0.2).decide_many(contract.OBSERVATION, {"pick": contract.PICK})
        self.assertEqual(caught.exception.status, StatusCode.MODEL_CALL_FAILED)
        self.assertIn("within", str(caught.exception))
