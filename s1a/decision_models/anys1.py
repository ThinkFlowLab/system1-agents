# coding: utf-8
"""AnyS1-4B served over HTTP: official ``serve_s1`` ``POST /decide``.

AnyS1 (https://arxiv.org/abs/2611.23751, "Thinking Fast, Anywhere") is a calibrated 4B pointer System-1
(Qwen3.5-4B-Base + rank-16 LoRA + a permutation-equivariant ``OptionInteractionHead``). The official server is
``python -m anys1.model.serve_s1 --checkpoint ...`` (default port 8895). The wire format is **not** the TypeSafe
System One body: ``state`` is a string, ``questions`` is a list of ``{instruction, options: [...]}``, and the
reply is ``{decisions: [{choice_idx, choice, p_max, probs}]}``. This adapter maps named option keys onto that
list and maps ``probs[i]`` back onto those keys. It never loads weights. Images are dropped; no screenshot
field is sent. Weights are Apache-2.0 and are not vendored. The server truncates state to 8,192 tokens
(``max_state``).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone

import httpx

from openjiuwen.core.common.exception.codes import StatusCode
from openjiuwen.core.common.exception.errors import build_error

from s1a.decision_models.base import DecisionModel
from s1a.decision_models.omnijev import omnijev_option
from s1a.decision_models.served import parse_server_timing
from s1a.decision_models.types import ChoiceQuestion, Json, NoulQuestion, Observation, Question, Reply, Usage
from s1a.decision_models.validation import unit_interval

DEFAULT_ANYS1_MODEL = "AnyS1-4B"
DEFAULT_ANYS1_PORT = 8895
ANYS1_TIMEOUT_S = 30.0
ANYS1_MAX_STATE_TOKENS = 8192  # official serve_s1 ``max_state``; the server truncates, this adapter does not
_RETRIED_TRANSPORT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadError)
_RETRIED_STATUSES = frozenset({502, 504})
_NOT_UP = (
    "anys1.model.serve_s1 listens at /decide once the checkpoint is loaded; start it per "
    "https://github.com/middle-chunjie/AnyS1 (python -m anys1.model.serve_s1 --checkpoint smSquirrel/AnyS1-4B) "
    "and point ANYS1_URL at it (default port 8895)"
)
_NOUL_TRUE, _NOUL_FALSE = "true", "false"
_YES, _NO = "Yes", "No"


def anys1_endpoint(url: str) -> tuple[str, str]:
    """Base URL and the POST target.

    Default path is official ``/decide``. A URL that already ends in ``/decide`` or ``/v1/systemone`` (the same
    handler on the official server) is kept as the endpoint.
    """
    raw = url.strip()
    if not raw:
        raise build_error(
            StatusCode.MODEL_SERVICE_CONFIG_ERROR,
            error_msg="ANYS1_URL must be a non-empty base URL, e.g. http://127.0.0.1:8895",
        )
    base = raw.rstrip("/")
    if base.endswith("/v1/systemone"):
        origin = base[: -len("/v1/systemone")].rstrip("/") or base
        return origin, base
    if base.endswith("/decide"):
        origin = base[: -len("/decide")].rstrip("/") or base
        return origin, base
    return base, f"{base}/decide"


def anys1_state(observation: Observation) -> str:
    """Official ``serve_s1`` reads ``state`` as a string; a dict observation is compact JSON. Images are omitted."""
    if isinstance(observation.state, str):
        return observation.state
    return json.dumps(observation.state, separators=(",", ":"), ensure_ascii=False)


def anys1_option(key: str, description: str | Json) -> str:
    """One listed option text: a string description (or the key when empty), else a flattened browser element row."""
    if isinstance(description, str):
        return description if description else key
    return omnijev_option(description)


def anys1_instruction(question: Question) -> str:
    """A plain instruction string (not a Jev instructions object)."""
    match question:
        case NoulQuestion():
            return question.question
        case ChoiceQuestion():
            parts: list[str] = []
            if question.goal:
                parts.append(question.goal)
            if question.operation:
                parts.append(question.operation)
            if question.rules:
                parts.extend(question.rules)
            return "\n".join(parts) or "Which option comes next?"
    raise TypeError(f"not a question: {question!r}")


def anys1_option_lists(question: Question) -> tuple[list[str], list[str]]:
    """Stable-order option texts and the ids they map back onto.

    Choice uses ``question.ids``. Noul is two options: the provided ``criteria`` labels for ``true`` then
    ``false``, or Yes/No when no criteria are given. The true/Yes probability becomes ``Noul.p``.
    """
    match question:
        case ChoiceQuestion():
            ids = list(question.ids)
            return [anys1_option(key, question.options[key]) for key in ids], ids
        case NoulQuestion():
            if question.criteria is not None:
                texts = [question.criteria[_NOUL_TRUE], question.criteria[_NOUL_FALSE]]
            else:
                texts = [_YES, _NO]
            return texts, [_NOUL_TRUE, _NOUL_FALSE]
    raise TypeError(f"not a question: {question!r}")


def anys1_questions(questions: Mapping[str, Question]) -> list[Json]:
    """The official ``questions`` list, in the caller's key order."""
    body: list[Json] = []
    for question in questions.values():
        options, _ids = anys1_option_lists(question)
        body.append({"instruction": anys1_instruction(question), "options": options})
    return body


def anys1_payload(body: object, *, expected: int) -> Json:
    """The official decision object, or a call failure when ``decisions`` is missing, not a list, or too short."""
    if not isinstance(body, dict) or not isinstance(body.get("decisions"), list):
        raise build_error(StatusCode.MODEL_CALL_FAILED, error_msg="anys1 returned no decisions list")
    decisions = body["decisions"]
    if len(decisions) < expected:
        raise build_error(
            StatusCode.MODEL_CALL_FAILED,
            error_msg=f"anys1 returned {len(decisions)} decisions, not {expected}",
        )
    return body


def _probs(fields: object, *, expected: int, name: str) -> list[float]:
    if not isinstance(fields, dict):
        raise build_error(StatusCode.MODEL_CALL_FAILED, error_msg=f"anys1 decision for {name!r} is not an object")
    raw = fields.get("probs")
    if not isinstance(raw, list):
        raise build_error(StatusCode.MODEL_CALL_FAILED, error_msg=f"anys1 decision for {name!r} has no probs list")
    if len(raw) != expected:
        raise build_error(
            StatusCode.MODEL_CALL_FAILED,
            error_msg=f"anys1 decision for {name!r} has {len(raw)} probs, not {expected}",
        )
    probs: list[float] = []
    for value in raw:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise build_error(
                StatusCode.MODEL_CALL_FAILED, error_msg=f"anys1 decision for {name!r} has a non-numeric probability"
            )
        probs.append(float(value))
    return probs


def _choice_idx(fields: dict[str, object], *, n: int, name: str) -> int:
    raw = fields.get("choice_idx")
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0 or raw >= n:
        raise build_error(
            StatusCode.MODEL_CALL_FAILED,
            error_msg=f"anys1 decision for {name!r} has an unusable choice_idx {raw!r}",
        )
    return raw


def anys1_answers(decisions: list[object], questions: Mapping[str, Question]) -> dict[str, Json]:
    """Map each official decision onto our named keys / noul probability, in question order."""
    answers: dict[str, Json] = {}
    for index, (name, question) in enumerate(questions.items()):
        fields = decisions[index]
        _texts, ids = anys1_option_lists(question)
        probs = _probs(fields, expected=len(ids), name=name)
        assert isinstance(fields, dict)
        confidence = fields.get("p_max")
        native = float(confidence) if unit_interval(confidence) else None
        if isinstance(question, NoulQuestion):
            answer: Json = {"noul": probs[0]}
            if native is not None:
                answer["confidence"] = native
            answers[name] = answer
            continue
        idx = _choice_idx(fields, n=len(ids), name=name)
        answer = {"choice": ids[idx], "probabilities": {key: probs[i] for i, key in enumerate(ids)}}
        if native is not None:
            answer["confidence"] = native
        answers[name] = answer
    return answers


class AnyS1Client:
    """HTTP to one official ``serve_s1`` endpoint: one deadline per decision, one transport / 502 / 504 retry."""

    def __init__(
        self,
        *,
        url: str,
        endpoint: str,
        timeout_s: float = ANYS1_TIMEOUT_S,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg=f"timeout_s must be a finite number above 0, not {timeout_s!r}",
            )
        self.url = url.rstrip("/")
        self.endpoint = endpoint
        self._timeout_s = timeout_s
        self._clock = clock
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)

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
                        error_msg=f"no served AnyS1 at {self.url}: {_NOT_UP}",
                    ) from exc
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED,
                    cause=exc,
                    error_msg=f"served AnyS1 unreachable at {self.url}: {exc}",
                ) from exc
            except httpx.HTTPError as exc:
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED,
                    cause=exc,
                    error_msg=f"served AnyS1 call failed at {self.url}: {exc}",
                ) from exc
            ms = round((time.perf_counter() - started) * 1000)
            if response.status_code in _RETRIED_STATUSES and not retried:
                retried = True
                continue
            if response.is_error:
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED,
                    error_msg=f"served AnyS1 failed (HTTP {response.status_code}): {response.text[:200].strip()}",
                )
            try:
                raw = response.json()
            except ValueError as exc:
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED, cause=exc, error_msg="served AnyS1 returned a malformed body"
                ) from exc
            return raw, ms, dict(response.headers)

    def _no_answer(self, cause: Exception | None) -> Exception:
        return build_error(
            StatusCode.MODEL_CALL_FAILED,
            cause=cause,
            error_msg=f"no answer from served AnyS1 at {self.url} within {self._timeout_s:g} s; {_NOT_UP}",
        )

    async def close(self) -> None:
        await self._client.aclose()


class AnyS1Model(DecisionModel):
    """AnyS1-4B behind official ``POST /decide``: choice and noul; text only."""

    name = "anys1"
    supports_images = False
    deterministic = True
    bills_input_tokens = False  # official serve_s1 reports no usage; do not price it at Jev's rate

    def __init__(self, client: AnyS1Client, *, model: str = DEFAULT_ANYS1_MODEL) -> None:
        if not model.strip():
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg="ANYS1_MODEL must be a non-empty model id, e.g. AnyS1-4B",
            )
        self._client = client
        self._model = model
        self._served_at: str | None = None

    @property
    def model(self) -> str:
        return self._model

    async def warm(self) -> None:
        self._served_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _served_by(self) -> Json:
        return {
            "url": self._client.url,
            "endpoint": self._client.endpoint,
            "path": "served",
            "checkpoint": self._model,
            "source": "served",
            "read_at": self._served_at,
            "max_state": ANYS1_MAX_STATE_TOKENS,
        }

    async def _decide(self, observation: Observation, questions: dict[str, Question]) -> Reply:
        body: Json = {"state": anys1_state(observation), "questions": anys1_questions(questions)}
        request_id = str(uuid.uuid4())
        raw, ms, headers = await self._client.decide(body, request_id)
        payload = anys1_payload(raw, expected=len(questions))
        answers = anys1_answers(payload["decisions"], questions)
        lower = {key.lower(): value for key, value in headers.items()}
        record: Json = {
            **payload,
            "url": self._client.url,
            "endpoint": self._client.endpoint,
            "request_id": request_id,
            "served_by": self._served_by(),
            "server_timing": parse_server_timing(lower.get("server-timing")),
        }
        return Reply(
            answers=answers,
            latency_ms=ms,
            usage=Usage.from_payload(payload.get("usage")),
            model=str(payload.get("model") or self._model),
            raw=record,
        )

    async def close(self) -> None:
        await self._client.close()

    @classmethod
    def from_env(cls) -> "AnyS1Model":
        """``ANYS1_URL`` (required) points at official ``serve_s1``; fail closed when it is unset or unusable.

        ``ANYS1_MODEL`` defaults to ``AnyS1-4B`` and is not sent on the wire (the official body has no model
        field). ``ANYS1_TIMEOUT_S`` is the per-decision deadline (default 30 s; raise for a CPU load).
        """
        model = (os.getenv("ANYS1_MODEL") or DEFAULT_ANYS1_MODEL).strip()
        if not model:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg="ANYS1_MODEL must be a non-empty model id, e.g. AnyS1-4B",
            )
        try:
            timeout_s = float(os.getenv("ANYS1_TIMEOUT_S") or ANYS1_TIMEOUT_S)
        except ValueError as exc:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR, cause=exc, error_msg="ANYS1_TIMEOUT_S must be a number"
            ) from exc
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg="ANYS1_TIMEOUT_S must be a finite number above 0",
            )
        url = (os.getenv("ANYS1_URL") or "").strip()
        if not url:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg=(
                    "--model anys1 needs ANYS1_URL (official serve_s1, e.g. http://127.0.0.1:8895); "
                    "there is no hosted AnyS1 API in this adapter"
                ),
            )
        origin, endpoint = anys1_endpoint(url)
        return cls(AnyS1Client(url=origin, endpoint=endpoint, timeout_s=timeout_s), model=model)
