# coding: utf-8
"""Decision 1.0 (Kai / Lux family) as a decision backend.

Decision 1.0 (https://arxiv.org/abs/2611.18629, Apache-2.0, vLLM Semantic Router) answers typed Choice, Noul and
Score questions over a caller-supplied state in one forward pass, with no generated text. The official paths are
``transformers.AutoModel.from_pretrained(..., trust_remote_code=True).system_one(...)`` and
``POST /v1/systemone`` on a ``vllm-sr serve --engine`` (or equivalent) endpoint, in the upstream System One request
format. This is not Jev, not Kev, and not Laya. ``score`` questions are out of scope: Agents has no ``ScoreQuestion``.
The family is text-only (no images). Shipped thresholds are uncalibrated (``uncalibrated_preset``; 0.5 when a
built-in question has no predicate). Weights are not vendored; CI never downloads them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import httpx

from openjiuwen.core.common.exception.codes import StatusCode
from openjiuwen.core.common.exception.errors import BaseError, build_error

from s1a.decision_models.base import DecisionModel
from s1a.decision_models.omnijev import omnijev_option
from s1a.decision_models.served import parse_server_timing
from s1a.decision_models.types import ChoiceQuestion, Json, NoulQuestion, Observation, Question, Reply, Usage

logger = logging.getLogger(__name__)

DEFAULT_DECISION10_MODEL = "vllm-sr/Decision-1.0-Kai-0.6B"
LEX_DECISION10_MODEL = "vllm-sr/Decision-1.0-Lex-0.6B"
EOS_DECISION10_MODEL = "vllm-sr/Decision-1.0-Eos-0.8B"
SOL_DECISION10_MODEL = "vllm-sr/Decision-1.0-Sol-2B"
NOX_DECISION10_MODEL = "vllm-sr/Decision-1.0-Nox-4B"
LUX_DECISION10_MODEL = "vllm-sr/Decision-1.0-Lux-9B"
DECISION10_TIMEOUT_S = 30.0
DECISION10_HEALTH_TIMEOUT_S = 2.0
# Encoder branch (Kai, Lex): 1,024 tokens. Decoder branch (Eos, Sol, Nox, Lux): 16,384 tokens.
DECISION10_ENCODER_TOKEN_BUDGET = 1024
DECISION10_DECODER_TOKEN_BUDGET = 16384
DECISION10_MODEL_ALIASES = {
    "kai": DEFAULT_DECISION10_MODEL,
    "kai-0.6b": DEFAULT_DECISION10_MODEL,
    "decision-1.0-kai-0.6b": DEFAULT_DECISION10_MODEL,
    "lex": LEX_DECISION10_MODEL,
    "lex-0.6b": LEX_DECISION10_MODEL,
    "decision-1.0-lex-0.6b": LEX_DECISION10_MODEL,
    "eos": EOS_DECISION10_MODEL,
    "eos-0.8b": EOS_DECISION10_MODEL,
    "decision-1.0-eos-0.8b": EOS_DECISION10_MODEL,
    "sol": SOL_DECISION10_MODEL,
    "sol-2b": SOL_DECISION10_MODEL,
    "decision-1.0-sol-2b": SOL_DECISION10_MODEL,
    "nox": NOX_DECISION10_MODEL,
    "nox-4b": NOX_DECISION10_MODEL,
    "decision-1.0-nox-4b": NOX_DECISION10_MODEL,
    "lux": LUX_DECISION10_MODEL,
    "lux-9b": LUX_DECISION10_MODEL,
    "decision-1.0-lux-9b": LUX_DECISION10_MODEL,
}
_RETRIED_TRANSPORT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadError)
_RETRIED_STATUSES = frozenset({502, 504})
_NOT_UP = (
    "a Decision 1.0 server listens at /v1/systemone once the checkpoint is loaded; start it with "
    "`vllm-sr serve vllm-sr/Decision-1.0-Kai-0.6B --engine` and point DECISION10_URL at the base URL"
)


def resolve_decision10_model(raw: str | None) -> str:
    """``DECISION10_MODEL``: a short alias, a Hugging Face id, or a local path. Default is Kai-0.6B."""
    value = (raw or "").strip()
    if not value:
        return DEFAULT_DECISION10_MODEL
    aliased = DECISION10_MODEL_ALIASES.get(value.lower())
    if aliased:
        return aliased
    return value


def decision10_question(question: Question) -> Json:
    """Choice / noul in the official System One shape: string instructions, string option labels.

    Decision 1.0 takes plain-language ``instructions`` (not Jev's instruction object). Browser element rows become
    their label and value via ``omnijev_option``. We do not send ``score`` questions or an ``assets`` / ``images``
    field: the family is documented as text-only.
    """
    match question:
        case ChoiceQuestion():
            parts = [question.goal, question.operation, *question.rules]
            return {
                "type": "choice",
                "instructions": "\n".join(part for part in parts if part) or "Which option comes next?",
                "criteria": {key: omnijev_option(description) for key, description in question.options.items()},
            }
        case NoulQuestion():
            body: Json = {"type": "noul", "instructions": question.question}
            if question.criteria:
                body["criteria"] = dict(question.criteria)
            return body
    raise TypeError(f"not a question: {question!r}")


def _answer_error(fields: Any) -> str | None:
    """The official ``error`` on one answer (``invalid_question``, ``max_length_exceeded``), if present."""
    if isinstance(fields, dict):
        error = fields.get("error")
        if isinstance(error, str) and error.strip():
            return error
    return None


def _official_http_failure(status: int, text: str) -> str:
    """A served error: prefer the official ``reason`` / ``code`` / per-answer ``error`` when the body has one."""
    snippet = text[:200].strip()
    reason = None
    question = None
    try:
        body = json.loads(text)
    except ValueError:
        body = None
    if isinstance(body, dict):
        reason = body.get("reason") or body.get("code")
        question = body.get("question")
        answers = body.get("answers")
        if isinstance(answers, dict):
            for name, fields in answers.items():
                error = _answer_error(fields)
                if error:
                    reason = error
                    question = name
                    break
        if not isinstance(reason, str) or not reason.strip():
            reason = None
        else:
            reason = reason.strip()
        if not isinstance(question, str) or not question.strip():
            question = None
    where = f" on {question}" if question else ""
    if reason:
        return f"served Decision 1.0 failed (HTTP {status}{where}): {reason}"
    return f"served Decision 1.0 failed (HTTP {status}): {snippet}"


def decision10_payload(body: object) -> Json:
    """The System One response: ``{\"answers\": {...}}``. Missing or malformed answers, or official question
    errors (``invalid_question``, ``max_length_exceeded``), fail closed."""
    if not isinstance(body, dict):
        raise build_error(StatusCode.MODEL_CALL_FAILED, error_msg="decision returned a malformed body")
    answers = body.get("answers")
    if not isinstance(answers, dict):
        raise build_error(StatusCode.MODEL_CALL_FAILED, error_msg="decision returned no answers object")
    for name, fields in answers.items():
        error = _answer_error(fields)
        if error:
            raise build_error(
                StatusCode.MODEL_CALL_FAILED,
                error_msg=f"decision failed on {name}: {error}",
            )
    return body


class Decision10Client:
    """HTTP to one Decision 1.0 server: ``POST /v1/systemone``, one deadline per decision, one transport / 502 / 504 retry."""

    def __init__(
        self,
        *,
        url: str,
        endpoint: str,
        api_key: str | None = None,
        timeout_s: float = DECISION10_TIMEOUT_S,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        health_url: str | None = None,
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg=f"timeout_s must be a finite number above 0, not {timeout_s!r}",
            )
        self.url = url.rstrip("/")
        self.endpoint = endpoint
        self.health_url = health_url
        self._timeout_s = timeout_s
        self._clock = clock
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(timeout=timeout_s, headers=headers, transport=transport)

    async def warm(self) -> Json:
        """``GET /health``; a vllm-sr runtime reports ``api_version`` (for example ``5.0.0``)."""
        if not self.health_url:
            return {}
        try:
            response = await asyncio.wait_for(
                self._client.get(self.health_url, timeout=DECISION10_HEALTH_TIMEOUT_S), DECISION10_HEALTH_TIMEOUT_S
            )
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise build_error(
                StatusCode.MODEL_CALL_FAILED, cause=exc, error_msg=f"no served Decision 1.0 at {self.url}: {_NOT_UP}"
            ) from exc
        except (TimeoutError, httpx.HTTPError) as exc:
            raise build_error(
                StatusCode.MODEL_CALL_FAILED,
                cause=exc,
                error_msg=f"served Decision 1.0 at {self.url} did not answer: {exc}",
            ) from exc
        if response.is_error:
            raise build_error(
                StatusCode.MODEL_CALL_FAILED,
                error_msg=f"served Decision 1.0 at {self.url} returned HTTP {response.status_code}",
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise build_error(
                StatusCode.MODEL_CALL_FAILED, cause=exc, error_msg="served Decision 1.0 returned a malformed body"
            ) from exc
        return body if isinstance(body, dict) else {}

    async def decide(self, body: Json, request_id: str) -> tuple[Json, int, dict[str, str]]:
        """One decision: the payload, its round trip in ms and the response headers."""
        headers = {"X-Request-Id": request_id}
        deadline = self._clock() + self._timeout_s
        retried = False
        while True:
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise self._no_answer(None)
            started = time.perf_counter()
            post = self._client.post(self.endpoint, json=body, headers=headers, timeout=remaining)
            try:
                response = await asyncio.wait_for(post, remaining)
            except TimeoutError as exc:
                raise self._no_answer(exc) from exc
            except _RETRIED_TRANSPORT as exc:
                if not retried:
                    retried = True
                    continue
                if isinstance(exc, httpx.ConnectError):
                    raise build_error(
                        StatusCode.MODEL_CALL_FAILED,
                        cause=exc,
                        error_msg=f"no served Decision 1.0 at {self.url}: {_NOT_UP}",
                    ) from exc
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED,
                    cause=exc,
                    error_msg=f"served Decision 1.0 unreachable at {self.url}: {exc}",
                ) from exc
            except httpx.HTTPError as exc:
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED,
                    cause=exc,
                    error_msg=f"served Decision 1.0 call failed at {self.url}: {exc}",
                ) from exc
            ms = round((time.perf_counter() - started) * 1000)
            if response.status_code in _RETRIED_STATUSES and not retried:
                retried = True
                continue
            if response.is_error:
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED,
                    error_msg=_official_http_failure(response.status_code, response.text),
                )
            try:
                raw = response.json()
            except ValueError as exc:
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED, cause=exc, error_msg="served Decision 1.0 returned a malformed body"
                ) from exc
            return decision10_payload(raw), ms, dict(response.headers)

    def _no_answer(self, cause: Exception | None) -> Exception:
        return build_error(
            StatusCode.MODEL_CALL_FAILED,
            cause=cause,
            error_msg=f"no answer from served Decision 1.0 at {self.url} within {self._timeout_s:g} s; {_NOT_UP}",
        )

    async def close(self) -> None:
        await self._client.aclose()


class Decision10Model(DecisionModel):
    """Decision 1.0 in process (``system_one``) or over ``POST /v1/systemone``; choice and noul; text only."""

    name = "decision"
    supports_images = False
    deterministic = True
    bills_input_tokens = False

    def __init__(
        self,
        *,
        model: str = DEFAULT_DECISION10_MODEL,
        client: Decision10Client | None = None,
        agent: Any = None,
    ) -> None:
        if (client is None) == (agent is None):
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg="Decision10Model needs exactly one of a served client or an in-process agent",
            )
        self._client = client
        self._agent = agent
        self._model = model
        self._served: Json = {}
        self._served_at: str | None = None
        self._warmed = False

    @property
    def model(self) -> str:
        return self._model

    @property
    def path(self) -> str:
        return "served" if self._client is not None else "in-process"

    async def warm(self) -> None:
        if self._client is None:
            self._warmed = True
            return
        self._served = await self._client.warm()
        self._served_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._warmed = True

    def _served_by(self) -> Json:
        if self._client is None:
            return {
                "path": "in-process",
                "checkpoint": self._model,
                "source": "load",
                "read_at": self._served_at,
            }
        return {
            "url": self._client.url,
            "path": "served",
            "checkpoint": self._served.get("model") or self._served.get("checkpoint") or self._model,
            "device": self._served.get("device"),
            "api_version": self._served.get("api_version"),
            "source": "health" if self._client.health_url else "served",
            "read_at": self._served_at,
        }

    async def _warm_once(self) -> None:
        if self._warmed or self._client is None or not self._client.health_url:
            return
        try:
            await self.warm()
        except BaseError as exc:
            logger.warning("[decision] could not read /health at %s: %s", self._client.url, exc)

    async def _decide(self, observation: Observation, questions: dict[str, Question]) -> Reply:
        asked = {name: decision10_question(question) for name, question in questions.items()}
        if self._client is not None:
            return await self._decide_served(observation, questions, asked)
        return await self._decide_in_process(observation, questions, asked)

    async def _decide_served(
        self, observation: Observation, questions: dict[str, Question], asked: dict[str, Json]
    ) -> Reply:
        assert self._client is not None
        # Official System One body: model + state + questions. No images or assets (the family is text-only).
        body: Json = {"model": self._model, "state": observation.state, "questions": asked}
        await self._warm_once()
        request_id = uuid.uuid4().hex
        payload, ms, headers = await self._client.decide(body, request_id)
        answers = payload["answers"]
        lower = {key.lower(): value for key, value in headers.items()}
        raw: Json = {
            **payload,
            "url": self._client.url,
            "request_id": request_id,
            "requested_model": self._model,
            "served_by": self._served_by(),
            "server_timing": parse_server_timing(lower.get("server-timing")),
        }
        return Reply(
            answers={name: answers[name] for name in questions if name in answers},
            latency_ms=ms,
            usage=Usage.from_payload(payload.get("usage")),
            model=str(payload.get("model") or self._model),
            raw=raw,
        )

    async def _decide_in_process(
        self, observation: Observation, questions: dict[str, Question], asked: dict[str, Json]
    ) -> Reply:
        assert self._agent is not None
        started = time.perf_counter()
        try:
            payload = await asyncio.to_thread(self._agent.system_one, state=observation.state, questions=asked)
        except (ValueError, RuntimeError, TypeError) as exc:
            raise build_error(
                StatusCode.MODEL_CALL_FAILED, cause=exc, error_msg=f"decision forward pass failed: {exc}"
            ) from exc
        ms = round((time.perf_counter() - started) * 1000)
        body = decision10_payload(payload)
        answers = body["answers"]
        raw: Json = {
            **body,
            "requested_model": self._model,
            "served_by": self._served_by(),
        }
        return Reply(
            answers={name: answers[name] for name in questions if name in answers},
            latency_ms=ms,
            usage=Usage.from_payload(body.get("usage")),
            model=str(body.get("model") or self._model),
            raw=raw,
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()

    @classmethod
    def from_env(cls) -> "Decision10Model":
        """``DECISION10_URL`` (served ``/v1/systemone``) wins when set; otherwise ``AutoModel.from_pretrained``.

        ``DECISION10_MODEL`` is ``kai`` (default), ``lex``, ``eos``, ``sol``, ``nox``, ``lux``, a Hugging Face id,
        or a local path. In-process loading uses the official card's ``trust_remote_code=True``.
        ``DECISION10_API_KEY`` is only for a gateway in front of the server (a local ``vllm-sr serve`` has no auth).
        """
        try:
            timeout_s = float(os.getenv("DECISION10_TIMEOUT_S") or DECISION10_TIMEOUT_S)
        except ValueError as exc:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR, cause=exc, error_msg="DECISION10_TIMEOUT_S must be a number"
            ) from exc
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg="DECISION10_TIMEOUT_S must be a finite number above 0",
            )
        model = resolve_decision10_model(os.getenv("DECISION10_MODEL"))
        url = (os.getenv("DECISION10_URL") or "").strip()
        if url:
            base = url.rstrip("/")
            client = Decision10Client(
                url=base,
                endpoint=f"{base}/v1/systemone",
                api_key=(os.getenv("DECISION10_API_KEY") or "").strip() or None,
                timeout_s=timeout_s,
                health_url=f"{base}/health",
            )
            return cls(client=client, model=model)
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg=(
                    "--model decision needs DECISION10_URL (a vllm-sr serve /v1/systemone, e.g. http://127.0.0.1:8000) "
                    "or the decision extra: uv sync --extra decision"
                ),
            ) from exc
        device = (os.getenv("DECISION10_DEVICE") or "").strip() or None
        try:
            # Official card: the repository ships its inference code; stock Transformers loads it this way.
            kwargs: dict[str, Any] = {"trust_remote_code": True}
            if device:
                kwargs["device"] = device
            agent = AutoModel.from_pretrained(model, **kwargs)
        except Exception as exc:  # missing repo, torch, or a failed download
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                cause=exc,
                error_msg=f"decision failed to load {model!r}: {exc}",
            ) from exc
        if not callable(getattr(agent, "system_one", None)):
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg="AutoModel.from_pretrained returned an object without a callable system_one(state, questions)",
            )
        return cls(agent=agent, model=model)
