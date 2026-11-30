# coding: utf-8
"""UltraBERT-JEV as an in-process encoder decision backend.

UltraBERT-JEV (https://arxiv.org/abs/2611.17867, Apache-2.0) picks one of a caller-supplied option list in a single
masked-LM forward pass: one mask token sits in front of each option, and option *k* is scored from the ``" yes"`` and
``" no"`` logits at that mask. There is no published server and no ``bev``-style package; inference is
``transformers.AutoModelForMaskedLM`` plus the card's exact prompt. This is not Laya, not Beveridge, and not hosted Jev.

Default checkpoint: ``Athekunal/ultrabert-jev-380m-sigmoid-norm``. ``ULTRABERT_JEV_MODEL`` selects that repo, one of the
other three official recipes, or a local path. Weights are not vendored; CI never downloads them. Load in fp32 and
never pass ``trust_remote_code=True`` (the base repo's remote code names the weights differently and would leave them
unloaded). The model is English and text-only; it was trained with inputs of at most 10,240 tokens (the encoder itself
accepts up to 32,768). Images are dropped, not sent — there is no screenshot field.

Noul is mapped onto a two-option choice: the provided ``criteria`` labels when present, otherwise Yes/No, and the
recipe-normalised probability of the true/Yes option becomes noul ``p``.

The card's sample ``decide()`` returns raw scores ``s``, not a probability distribution. ``decide_many`` requires
probabilities in [0, 1] that cover the offered keys and sum to 1, so the adapter applies the recipe that belongs to
the selected checkpoint (see ``RECIPES``). For ``sqrt-softplus`` that is square-root softplus of ``s``, divided by the
sum — the official card's score/loss, not softmax over raw ``s``.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from collections.abc import Callable, Mapping
from importlib import metadata
from typing import Any

from openjiuwen.core.common.exception.codes import StatusCode
from openjiuwen.core.common.exception.errors import BaseError, build_error

from s1a.decision_models.base import DecisionModel
from s1a.decision_models.omnijev import omnijev_option
from s1a.decision_models.types import ChoiceQuestion, Json, NoulQuestion, Observation, Question, Reply, Usage

DEFAULT_CHECKPOINT = "Athekunal/ultrabert-jev-380m-sigmoid-norm"
DEFAULT_RECIPE = "sigmoid-norm"
DEFAULT_DEVICE = "cpu"
MASK_TOKEN = "<|mask|>"  # tokenizer_config of the official UltraBERT-JEV checkpoints and of dmis-lab/UltraBERT-380M
YES_TOKEN = " yes"  # leading space; the card trains on these exact tokens
NO_TOKEN = " no"
DEVICES = frozenset({"cpu", "cuda", "mps"})
# Official card (Athekunal/ultrabert-jev-380m-sigmoid-norm): how *s* is built, then how *s* becomes probabilities.
# softmax-yes uses the " yes" logit alone; the other three use " yes" minus " no".
RECIPES = {
    "softmax-yes": "softmax over the ' yes' logits",
    "softmax-yesno": "softmax over (' yes' - ' no')",
    "sigmoid-norm": "sigmoid of (' yes' - ' no'), then divide by the sum",
    "sqrt-softplus": "square-root softplus of (' yes' - ' no'), then divide by the sum",
}
OFFICIAL_CHECKPOINTS = {
    "Athekunal/ultrabert-jev-380m-sigmoid-norm": "sigmoid-norm",
    "Athekunal/ultrabert-jev-380m-softmax-yes": "softmax-yes",
    "Athekunal/ultrabert-jev-380m-softmax-yesno": "softmax-yesno",
    "Athekunal/ultrabert-jev-380m-sqrt-softplus": "sqrt-softplus",
}
MODEL_ALIASES = {
    "sigmoid-norm": "Athekunal/ultrabert-jev-380m-sigmoid-norm",
    "default": "Athekunal/ultrabert-jev-380m-sigmoid-norm",
    "softmax-yes": "Athekunal/ultrabert-jev-380m-softmax-yes",
    "softmax-yesno": "Athekunal/ultrabert-jev-380m-softmax-yesno",
    "sqrt-softplus": "Athekunal/ultrabert-jev-380m-sqrt-softplus",
}
# Longer names first so "softmax-yesno" is not read as "softmax-yes".
_RECIPE_IN_NAME = ("softmax-yesno", "softmax-yes", "sigmoid-norm", "sqrt-softplus")
_HUB_PREFIXES = ("https://huggingface.co/", "http://huggingface.co/")


def resolve_checkpoint(raw: str | None) -> str:
    """``ULTRABERT_JEV_MODEL``: a short recipe alias, a Hugging Face id (or hub URL), or a local path."""
    value = (raw or "").strip()
    if not value:
        return DEFAULT_CHECKPOINT
    aliased = MODEL_ALIASES.get(value.lower())
    if aliased:
        return aliased
    for prefix in _HUB_PREFIXES:
        if value.startswith(prefix):
            value = value[len(prefix) :].strip("/")
            break
    return value


def resolve_recipe(checkpoint: str, raw: str | None = None) -> str:
    """The recipe for ``checkpoint``. ``ULTRABERT_JEV_RECIPE`` wins when set.

    Official ids and names containing a recipe (including ``sigmoid-norm``, the default checkpoint's recipe) are
    inferred. A local path whose name does not contain a recipe must set ``ULTRABERT_JEV_RECIPE``; we do not guess
    the default recipe for an unrelated path.
    """
    explicit = (raw or "").strip().lower()
    if explicit:
        if explicit not in RECIPES:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg=f"ULTRABERT_JEV_RECIPE must be one of {sorted(RECIPES)}, not {raw!r}",
            )
        return explicit
    official = OFFICIAL_CHECKPOINTS.get(checkpoint)
    if official:
        return official
    lowered = checkpoint.lower()
    for recipe in _RECIPE_IN_NAME:
        if recipe in lowered:
            return recipe
    raise build_error(
        StatusCode.MODEL_SERVICE_CONFIG_ERROR,
        error_msg=(
            f"checkpoint {checkpoint!r} does not name a recipe; set ULTRABERT_JEV_RECIPE to one of {sorted(RECIPES)}"
        ),
    )


def resolve_device(raw: str | None) -> str:
    value = (raw or "").strip() or DEFAULT_DEVICE
    if value not in DEVICES:
        raise build_error(
            StatusCode.MODEL_SERVICE_CONFIG_ERROR,
            error_msg=f"ULTRABERT_JEV_DEVICE must be one of {sorted(DEVICES)}, not {raw!r}",
        )
    return value


def state_passages(state: Json | str) -> list[str]:
    """The card takes a list of passages; a string state is one passage, a dict is one compact JSON passage."""
    if isinstance(state, str):
        return [state]
    return [json.dumps(state, ensure_ascii=False)]


def choice_question_text(question: ChoiceQuestion) -> str:
    parts = [question.goal, question.operation, *question.rules]
    return "\n".join(part for part in parts if part) or "Which option comes next?"


def choice_options(question: ChoiceQuestion) -> tuple[list[str], list[str]]:
    """Offered keys and the string labels the prompt shows (a browser element row becomes its label and value)."""
    keys = list(question.options)
    return keys, [omnijev_option(question.options[key]) for key in keys]


def noul_options(question: NoulQuestion) -> tuple[list[str], list[str]]:
    """Two-option Yes/No (or the provided ``criteria`` labels). Index 0 is the true/Yes option, whose *p* is noul."""
    if question.criteria:
        return ["true", "false"], [question.criteria["true"], question.criteria["false"]]
    return ["true", "false"], ["Yes", "No"]


def build_prompt(state: list[str], question: str, options: list[str], mask_token: str = MASK_TOKEN) -> str:
    """The exact prompt the official card trains on: one mask in front of each option."""
    text = "State: " + "".join(part + "\n\n" for part in state) + question + "\n"
    text += "Mark the correct option with yes and every other option with no.\nOptions:\n"
    text += "\n".join(f"[{k}] {mask_token} {option}" for k, option in enumerate(options, 1))
    return text


def raw_scores(mask_logits: list[list[float]], yes_id: int, no_id: int, recipe: str) -> list[float]:
    """Per-option *s* from the mask-position logits, using the selected recipe's score."""
    scores: list[float] = []
    for row in mask_logits:
        yes = row[yes_id]
        scores.append(yes if recipe == "softmax-yes" else yes - row[no_id])
    return scores


def _softmax(scores: list[float]) -> list[float]:
    peak = max(scores)
    exps = [math.exp(score - peak) for score in scores]
    total = sum(exps)
    return [value / total for value in exps]


def _sigmoid(score: float) -> float:
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    exp = math.exp(score)
    return exp / (1.0 + exp)


def _softplus(score: float) -> float:
    if score >= 0:
        return score + math.log1p(math.exp(-score))
    return math.log1p(math.exp(score))


def _normalise_positive(values: list[float]) -> list[float]:
    total = sum(values)
    if total <= 0:
        return [1.0 / len(values)] * len(values)
    return [value / total for value in values]


def normalise_scores(scores: list[float], recipe: str) -> list[float]:
    """Turn raw scores *s* into a probability distribution by the selected recipe."""
    if not scores:
        raise build_error(StatusCode.MODEL_CALL_FAILED, error_msg="ultrabert-jev produced no option scores")
    if recipe in ("softmax-yes", "softmax-yesno"):
        return _softmax(scores)
    if recipe == "sigmoid-norm":
        return _normalise_positive([_sigmoid(score) for score in scores])
    if recipe == "sqrt-softplus":
        return _normalise_positive([math.sqrt(_softplus(score)) for score in scores])
    raise build_error(
        StatusCode.MODEL_SERVICE_CONFIG_ERROR,
        error_msg=f"unknown UltraBERT-JEV recipe {recipe!r}",
    )


def yes_no_token_ids(tokenizer: Any) -> tuple[int, int]:
    """The ids of ``" yes"`` and ``" no"`` (leading space). A multi-token encoding is a config error."""

    def _one(token: str) -> int:
        ids = tokenizer(token, add_special_tokens=False)["input_ids"]
        if not ids or len(ids) != 1:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg=f"ultrabert-jev expected {token!r} to be one token, got {ids!r}",
            )
        return int(ids[0])

    return _one(YES_TOKEN), _one(NO_TOKEN)


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def load_kwargs(dtype: Any) -> dict[str, Any]:
    """Flags every official load must pass: fp32 weights, and never ``trust_remote_code=True``."""
    return {"dtype": dtype, "trust_remote_code": False}


def load_encoder(checkpoint: str, device: str) -> tuple[Any, Any]:
    """Tokenizer and MaskedLM in fp32, without remote code. Imported here so the module imports without the extra."""
    try:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except ImportError as exc:
        raise build_error(
            StatusCode.MODEL_SERVICE_CONFIG_ERROR,
            error_msg="--model ultrabert-jev needs the ultrabert-jev extra: uv sync --extra ultrabert-jev",
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)
    encoder = AutoModelForMaskedLM.from_pretrained(checkpoint, **load_kwargs(torch.float32))
    return tokenizer, encoder.to(device).eval()


class UltraBertJevModel(DecisionModel):
    """In-process UltraBERT-JEV: one masked-LM forward pass per question, on a thread."""

    name = "ultrabert-jev"
    supports_images = False
    deterministic = True
    bills_input_tokens = False

    def __init__(
        self,
        *,
        checkpoint: str = DEFAULT_CHECKPOINT,
        recipe: str = DEFAULT_RECIPE,
        device: str = DEFAULT_DEVICE,
        tokenizer: Any | None = None,
        encoder: Any | None = None,
        run_forward: Callable[[str, str], tuple[list[float], int]] | None = None,
        script: list[dict[str, Json]] | None = None,
        versions: Mapping[str, str] | None = None,
    ) -> None:
        if recipe not in RECIPES:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg=f"unknown UltraBERT-JEV recipe {recipe!r}",
            )
        self._checkpoint = checkpoint
        self._recipe = recipe
        self._device = device
        self._tokenizer = tokenizer
        self._encoder = encoder
        self._run_forward = run_forward
        self._script = list(script or [])
        self._versions = dict(versions) if versions is not None else {}

    @property
    def model(self) -> str:
        return self._checkpoint

    @property
    def recipe(self) -> str:
        return self._recipe

    def _provenance(self) -> Json:
        return {
            "checkpoint": self._checkpoint,
            "recipe": self._recipe,
            "recipe_detail": RECIPES[self._recipe],
            "device": self._device,
            "transformers": self._versions.get("transformers") or package_version("transformers"),
            "torch": self._versions.get("torch") or package_version("torch"),
        }

    def _prompt_for(self, observation: Observation, question: Question) -> tuple[list[str], list[str], str]:
        passages = state_passages(observation.state)
        match question:
            case ChoiceQuestion():
                keys, labels = choice_options(question)
                text = choice_question_text(question)
            case NoulQuestion():
                keys, labels = noul_options(question)
                text = question.question
        mask = getattr(self._tokenizer, "mask_token", None) or MASK_TOKEN
        return keys, labels, build_prompt(passages, text, labels, mask)

    def _scores_for(self, prompt: str, n_options: int) -> tuple[list[float], int]:
        if self._run_forward is not None:
            return self._run_forward(prompt, self._recipe)
        if self._tokenizer is None or self._encoder is None:
            raise build_error(
                StatusCode.MODEL_SERVICE_CONFIG_ERROR,
                error_msg="ultrabert-jev has no encoder; load it with from_env or pass a stub",
            )
        import torch

        yes_id, no_id = yes_no_token_ids(self._tokenizer)
        encoded = self._tokenizer(prompt, return_tensors="pt")
        encoded = {key: value.to(self._device) for key, value in encoded.items() if hasattr(value, "to")}
        with torch.no_grad():
            logits = self._encoder(**encoded).logits[0]
        masks = (encoded["input_ids"][0] == self._tokenizer.mask_token_id).nonzero()
        if masks.ndim == 2:
            masks = masks[:, 0]
        mask_ids = [int(index) for index in masks.tolist()]
        if len(mask_ids) != n_options:
            raise build_error(
                StatusCode.MODEL_CALL_FAILED,
                error_msg=(
                    f"ultrabert-jev prompt has {len(mask_ids)} mask(s) for {n_options} option(s); "
                    "the card places one mask in front of each option"
                ),
            )
        mask_logits = [logits[index].tolist() for index in mask_ids]
        return raw_scores(mask_logits, yes_id, no_id, self._recipe), int(encoded["input_ids"].shape[-1])

    def _answer(self, observation: Observation, question: Question) -> tuple[Json, int]:
        keys, _labels, prompt = self._prompt_for(observation, question)
        scores, input_tokens = self._scores_for(prompt, len(keys))
        if len(scores) != len(keys):
            raise build_error(
                StatusCode.MODEL_CALL_FAILED,
                error_msg=f"ultrabert-jev returned {len(scores)} score(s) for {len(keys)} option(s)",
            )
        probabilities = normalise_scores(scores, self._recipe)
        distribution = {key: probability for key, probability in zip(keys, probabilities, strict=True)}
        if isinstance(question, NoulQuestion):
            p = distribution["true"]
            return {"noul": p, "confidence": max(p, 1.0 - p)}, input_tokens
        key = max(distribution, key=lambda name: distribution[name])
        return {"choice": key, "probabilities": distribution, "confidence": distribution[key]}, input_tokens

    def _forward_all(self, observation: Observation, questions: dict[str, Question]) -> tuple[dict[str, Json], int]:
        if self._script:
            return dict(self._script.pop(0)), 0
        answers: dict[str, Json] = {}
        total = 0
        for name, question in questions.items():
            answer, input_tokens = self._answer(observation, question)
            answers[name] = answer
            total += input_tokens
        return answers, total

    async def _decide(self, observation: Observation, questions: dict[str, Question]) -> Reply:
        started = time.perf_counter()
        try:
            answers, input_tokens = await asyncio.to_thread(self._forward_all, observation, questions)
        except BaseError:
            raise
        except (ValueError, RuntimeError) as exc:
            raise build_error(
                StatusCode.MODEL_CALL_FAILED, cause=exc, error_msg=f"ultrabert-jev forward pass failed: {exc}"
            ) from exc
        ms = round((time.perf_counter() - started) * 1000)
        raw: Json = {"answers": answers, **self._provenance()}
        return Reply(
            answers=answers,
            latency_ms=ms,
            usage=Usage(input_tokens=input_tokens, output_tokens=0),
            model=self._checkpoint,
            raw=raw,
        )

    @classmethod
    def from_env(cls) -> "UltraBertJevModel":
        """``ULTRABERT_JEV_MODEL``, ``ULTRABERT_JEV_RECIPE``, ``ULTRABERT_JEV_DEVICE`` (default CPU).

        The recipe is inferred from an official checkpoint id or a name that contains one; otherwise
        ``ULTRABERT_JEV_RECIPE`` is required. Loads in fp32 with ``trust_remote_code=False``.
        """
        checkpoint = resolve_checkpoint(os.getenv("ULTRABERT_JEV_MODEL"))
        recipe = resolve_recipe(checkpoint, os.getenv("ULTRABERT_JEV_RECIPE"))
        device = resolve_device(os.getenv("ULTRABERT_JEV_DEVICE"))
        tokenizer, encoder = load_encoder(checkpoint, device)
        return cls(
            checkpoint=checkpoint,
            recipe=recipe,
            device=device,
            tokenizer=tokenizer,
            encoder=encoder,
            versions={"transformers": package_version("transformers"), "torch": package_version("torch")},
        )
