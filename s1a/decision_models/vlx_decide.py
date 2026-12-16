# coding: utf-8
"""VLX-Decide served over HTTP: the official ``vlx_decide_server.py`` ``POST /v1/systemone``.

VLX-Decide (https://arxiv.org/abs/2612.11416, OmAI Lab) maps an instruction and a multimodal context (text, JSON
state, images) to a distribution over the supplied candidates in one forward pass. The bundled server
(``python vlx_decide_server.py --model . --device cuda:0``, default port 8000) speaks System One:
``{"state", "questions": {id: {...}}, "images": [data URL, ...]}`` in, ``{"model", "answers": {id: ...},
"usage": {"latency_ms"}}`` out. Images go in the top-level ``images`` list as base64 data URLs; unlike OneJev no
``<image:N>`` marker is added, because the model rejects a literal image/video placeholder token in the state or
a question. A question the server cannot answer comes back inside ``answers`` as ``{"error":
"invalid_question" | "max_length_exceeded" | "invalid_model_output", ...}``; that fails the decision.

VLX's shipped ``confidence`` is one minus the normalised entropy (the Decision 2.0 measure). It is passed through
as the answer's ``confidence``, which validation keeps as ``backend_confidence``; the contract ``confidence``
stays ``max_k p_k``. Weights are preview and under the OmAI Model License v1.0 (not Apache-2.0); this adapter
never loads or vendors them. Video input and the ``score`` head are out of scope.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import math
import os
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone

import httpx

from openjiuwen.core.common.exception.codes import StatusCode
from openjiuwen.core.common.exception.errors import BaseError, build_error

from s1a.decision_models.base import DecisionModel
from s1a.decision_models.jev import jev_question
from s1a.decision_models.served import parse_server_timing
from s1a.decision_models.types import Image, Json, Observation, Question, Reply, Usage

logger = logging.getLogger(__name__)

DEFAULT_VLX_DECIDE_MODEL = "VLX-Decide-1.0-2B"
DEFAULT_VLX_DECIDE_PORT = 8000
VLX_DECIDE_TIMEOUT_S = 30.0  # one multimodal forward pass; raise for 27B or a cold load
VLX_DECIDE_HEALTH_TIMEOUT_S = 2.0
VLX_MAX_IMAGE_BYTES = 8_000_000  # the server's per-image limit (MAX_IMAGE_BYTES)
_RETRIED_TRANSPORT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadError)
_RETRIED_STATUSES = frozenset({502, 504})
_MEDIA_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
_NOT_UP = (
    "vlx_decide_server.py listens at /v1/systemone once the checkpoint is loaded; start it per "
    "https://github.com/om-ai-lab/VLX-Decide (python vlx_decide_server.py --model . --device cuda:0) "
    "and point VLX_DECIDE_URL at it (default port 8000)"
)


def vlx_decide_endpoint(url: str) -> tuple[str, str]:
    """Base URL and the POST target.

    Default path is the official ``/v1/systemone``. A URL that already ends in ``/v1/systemone`` is kept as the
    endpoint.
    """
    raw = url.strip()
    if not raw:
        raise build_error(
            StatusCode.MODEL_SERVICE_CONFIG_ERROR,
            error_msg="VLX_DECIDE_URL must be a non-empty base URL, e.g. http://127.0.0.1:8000",
        )
    base = raw.rstrip("/")
    if base.endswith("/v1/systemone"):
        origin = base[: -len("/v1/systemone")].rstrip("/") or base
        return origin, base
    return base, f"{base}/v1/systemone"


def vlx_decide_image(image: Image, index: int) -> tuple[str, Json]:
    """One ``images`` entry (a base64 data URL) and the digest/size the step record keeps instead of the bytes."""
    if image.media_type not in _MEDIA_TYPES:
        raise build_error(
            StatusCode.MODEL_CALL_FAILED,
            error_msg=f"vlx-decide cannot send media type {image.media_type!r}; use PNG, JPEG or WebP",
        )
    if not image.data:
        raise build_error(StatusCode.MODEL_CALL_FAILED, error_msg="vlx-decide cannot send an empty screenshot")
    if len(image.data) > VLX_MAX_IMAGE_BYTES:
        raise build_error(
            StatusCode.MODEL_CALL_FAILED,
            error_msg=(
                f"vlx-decide screenshot {index} is {len(image.data):,} bytes; the server accepts at most "
                f"{VLX_MAX_IMAGE_BYTES:,} bytes per image"
            ),
        )
    data_url = f"data:{image.media_type};base64,{base64.b64encode(image.data).decode('ascii')}"
    record: Json = {
        "index": index,
        "sha256": hashlib.sha256(image.data).hexdigest(),
        "media_type": image.media_type,
        "bytes": len(image.data),
    }
    return data_url, record


def vlx_decide_body(observation: Observation, questions: Mapping[str, Question]) -> tuple[Json, list[Json]]:
    """The official request body and the per-image records (digest and size, never the bytes).

    The state is sent as given (object or text). ``images`` is present only when the observation carries
    images, in observation order. Questions use the TypeSafe System One shape (``type``, ``instructions``,
    ``criteria``), which the server's ``normalize_question`` accepts.
    """
    body: Json = {
        "state": observation.state,
        "questions": {name: jev_question(question) for name, question in questions.items()},
    }
    records: list[Json] = []
    if observation.images:
        images: list[str] = []
        for index, image in enumerate(observation.images):
            data_url, record = vlx_decide_image(image, index)
            images.append(data_url)
            records.append(record)
        body["images"] = images
    return body, records


def vlx_decide_answers(payload: object, questions: Mapping[str, Question]) -> tuple[Json, dict[str, Json]]:
    """The reply object and its answers for the asked questions.

    ``MODEL_CALL_FAILED`` when ``answers`` is missing or not an object, when an asked question has no answer, or
    when an asked question came back as a per-question error (``invalid_question`` and friends).
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("answers"), dict):
        raise build_error(StatusCode.MODEL_CALL_FAILED, error_msg="vlx-decide returned no answers object")
    answers = payload["answers"]
    mapped: dict[str, Json] = {}
    for name in questions:
        if name not in answers:
            raise build_error(StatusCode.MODEL_CALL_FAILED, error_msg=f"vlx-decide returned no answer for {name!r}")
        answer = answers[name]
        if isinstance(answer, dict) and answer.get("error"):
            message = str(answer.get("message") or "").strip()
            raise build_error(
                StatusCode.MODEL_CALL_FAILED,
                error_msg=f"vlx-decide could not answer {name!r}: {answer['error']}"
                + (f" ({message})" if message else ""),
            )
        mapped[name] = answer if isinstance(answer, dict) else {}
    return payload, mapped


class VLXDecideClient:
    """HTTP to one official ``vlx_decide_server.py``: one deadline per decision, one transport / 502 / 504 retry."""

    def __init__(
        self,
        *,
        url: str,
        endpoint: str,
        timeout_s: float = VLX_DECIDE_TIMEOUT_S,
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

    async def health(self) -> Json:
        """``GET /health`` once: ``{"status": "ready", "model": ..., "arch": ..., "pointer_pool": ...}``."""
        try:
            response = await asyncio.wait_for(
                self._client.get(f"{self.url}/health", timeout=VLX_DECIDE_HEALTH_TIMEOUT_S),
                VLX_DECIDE_HEALTH_TIMEOUT_S,
            )
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise build_error(
                StatusCode.MODEL_CALL_FAILED, cause=exc, error_msg=f"no served VLX-Decide at {self.url}: {_NOT_UP}"
            ) from exc
        except (TimeoutError, httpx.HTTPError) as exc:
            raise build_error(
                StatusCode.MODEL_CALL_FAILED,
                cause=exc,
                error_msg=f"served VLX-Decide at {self.url} did not answer /health: {exc}",
            ) from exc
        if response.is_error:
            raise build_error(
                StatusCode.MODEL_CALL_FAILED,
                error_msg=f"served VLX-Decide at {self.url} returned HTTP {response.status_code} on /health",
            )
        try:
            body = response.json()
        except ValueError:
            return {}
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
                        error_msg=f"no served VLX-Decide at {self.url}: {_NOT_UP}",
                    ) from exc
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED,
                    cause=exc,
                    error_msg=f"served VLX-Decide unreachable at {self.url}: {exc}",
                ) from exc
            except httpx.HTTPError as exc:
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED,
                    cause=exc,
                    error_msg=f"served VLX-Decide call failed at {self.url}: {exc}",
                ) from exc
            ms = round((time.perf_counter() - started) * 1000)
            if response.status_code in _RETRIED_STATUSES and not retried:
                retried = True
                continue
            if response.is_error:
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED,
                    error_msg=f"served VLX-Decide failed (HTTP {response.status_code}): {response.text[:200].strip()}",
                )
            try:
                raw = response.json()
            except ValueError as exc:
                raise build_error(
                    StatusCode.MODEL_CALL_FAILED, cause=exc, error_msg="served VLX-Decide returned a malformed body"
                ) from exc
            return raw, ms, dict(response.headers)

    def _no_answer(self, cause: Exception | None) -> Exception:
        return build_error(
            StatusCode.MODEL_CALL_FAILED,
            cause=cause,
            error_msg=f"no answer from served VLX-Decide at {self.url} within {self._timeout_s:g} s; {_NOT_UP}",
        )

    async def close(self) -> None:
        await self._client.aclose()


class VLXDecideModel(DecisionModel):
    """VLX-Decide (2B / 27B) behind the official server: choice and noul, text or screenshots."""

    name = "vlx-decide"
    supports_images = True
    deterministic = True
    bills_input_tokens = False  # the server reports latency only, no token counts

    def __init__(self, client: VLXDecideClient, *, model: str = DEFAULT_VLX_DECIDE_MODEL) -> None:
        if not model.strip():
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg="VLX_DECIDE_MODEL must be a non-empty model id, e.g. VLX-Decide-1.0-2B",
            )
        self._client = client
        self._model = model
        self._health: Json = {}
        self._health_at: str | None = None
        self._health_read = False

    @property
    def model(self) -> str:
        return self._model

    async def warm(self) -> None:
        self._health = await self._client.health()
        self._health_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._health_read = True

    async def _read_health_once(self) -> None:
        if self._health_read:
            return
        self._health_read = True
        try:
            self._health = await self._client.health()
            self._health_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        except BaseError as exc:  # provenance only; the decision itself reports an unreachable server
            logger.warning("[vlx-decide] could not read /health at %s: %s", self._client.url, exc)

    def _served_by(self) -> Json:
        return {
            "url": self._client.url,
            "endpoint": self._client.endpoint,
            "path": "served",
            "checkpoint": self._health.get("model") or self._model,
            "arch": self._health.get("arch"),
            "source": "health" if self._health else "configured",
            "read_at": self._health_at,
        }

    async def _decide(self, observation: Observation, questions: dict[str, Question]) -> Reply:
        body, records = vlx_decide_body(observation, questions)
        await self._read_health_once()
        request_id = uuid.uuid4().hex
        raw, ms, headers = await self._client.decide(body, request_id)
        payload, answers = vlx_decide_answers(raw, questions)
        lower = {key.lower(): value for key, value in headers.items()}
        record: Json = {
            **payload,
            "url": self._client.url,
            "endpoint": self._client.endpoint,
            "request_id": request_id,
            "served_by": self._served_by(),
            "server_timing": parse_server_timing(lower.get("server-timing")),
            "sent_images": records,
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
    def from_env(cls) -> "VLXDecideModel":
        """``VLX_DECIDE_URL`` (required) points at the official server; fail closed when it is unset or unusable.

        ``VLX_DECIDE_MODEL`` (default ``VLX-Decide-1.0-2B``) is the recorded model id when the reply names none;
        the official body has no model field. ``VLX_DECIDE_TIMEOUT_S`` is the per-decision deadline (default 30 s).
        """
        model = (os.getenv("VLX_DECIDE_MODEL") or DEFAULT_VLX_DECIDE_MODEL).strip()
        if not model:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg="VLX_DECIDE_MODEL must be a non-empty model id, e.g. VLX-Decide-1.0-2B",
            )
        try:
            timeout_s = float(os.getenv("VLX_DECIDE_TIMEOUT_S") or VLX_DECIDE_TIMEOUT_S)
        except ValueError as exc:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR, cause=exc, error_msg="VLX_DECIDE_TIMEOUT_S must be a number"
            ) from exc
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg="VLX_DECIDE_TIMEOUT_S must be a finite number above 0",
            )
        url = (os.getenv("VLX_DECIDE_URL") or "").strip()
        if not url:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg=(
                    "--model vlx-decide needs VLX_DECIDE_URL (official vlx_decide_server.py, e.g. "
                    "http://127.0.0.1:8000); there is no hosted VLX-Decide API in this adapter"
                ),
            )
        origin, endpoint = vlx_decide_endpoint(url)
        return cls(VLXDecideClient(url=origin, endpoint=endpoint, timeout_s=timeout_s), model=model)
