# coding: utf-8
"""Calibration and selective-prediction arithmetic for the calibration audit (#143). Pure functions over rows.

A row is one asked item: ``ok`` (the chosen key is accepted), ``probabilities`` (the full vector, or ``None`` when the
decision failed) and ``backend_confidence`` (the backend's own number, when it sent one).

Two confidence signals are kept apart, as #89 made them:

- ``max_p``: ``max_k p_k`` of the probability vector, which is what ``Choice.confidence`` always is since #89.
- ``shipped``: the backend's own ``backend_confidence`` (Laya's normalised entropy, Jev's margin, ...).

A failed decision stays in the accuracy and coverage denominators as wrong and never automated; it has no confidence,
so it is left out of ECE and counted under ``unscored``.
"""

from __future__ import annotations

import math
import random
from typing import Any

Row = dict[str, Any]
SIGNALS = ("max_p", "shipped")
LOG_T_LIMIT = 4.0  # temperature search range: exp(-4) .. exp(4), about 0.018 .. 55
_EPS = 1e-12


def split_halves(rows: list[Row], seed: int) -> tuple[list[Row], list[Row]]:
    """A seeded, label-stratified half/half split: ``(calibration, held_out)``.

    Within each accepted key the ids are sorted, shuffled with ``seed``, and dealt alternately, calibration first.
    """
    groups: dict[str, list[Row]] = {}
    for row in sorted(rows, key=lambda r: str(r["id"])):
        groups.setdefault("/".join(row["accept"]), []).append(row)
    rng = random.Random(seed)
    calibration: list[Row] = []
    held_out: list[Row] = []
    for label in sorted(groups):
        group = groups[label]
        rng.shuffle(group)
        calibration.extend(group[0::2])
        held_out.extend(group[1::2])
    return calibration, held_out


def temperature_scale(probabilities: dict[str, float], temperature: float) -> dict[str, float]:
    """``softmax(log p / T)``: T > 1 flattens the vector (lowers max-p), T < 1 sharpens it. The argmax never moves."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logs = {key: math.log(max(p, _EPS)) / temperature for key, p in probabilities.items()}
    top = max(logs.values())
    weights = {key: math.exp(value - top) for key, value in logs.items()}
    total = sum(weights.values())
    return {key: weight / total for key, weight in weights.items()}


def signal(row: Row, name: str, *, temperature: float = 1.0) -> float | None:
    """The row's confidence on ``name`` (``max_p`` or ``shipped``); ``None`` when the row has none."""
    if name == "shipped":
        value = row.get("backend_confidence")
        return None if value is None else float(value)
    if name != "max_p":
        raise ValueError(f"unknown confidence signal {name!r}; one of {SIGNALS}")
    probabilities = row.get("probabilities")
    if not probabilities:
        return None
    scaled = temperature_scale(probabilities, temperature) if temperature != 1.0 else probabilities
    return float(max(scaled.values()))


def accuracy(rows: list[Row]) -> float | None:
    return sum(bool(r["ok"]) for r in rows) / len(rows) if rows else None


def ece(rows: list[Row], name: str, *, bins: int = 10, temperature: float = 1.0) -> dict[str, Any]:
    """Equal-width ECE of one confidence signal against correctness, with the reliability bins.

    ``gap`` is mean confidence minus accuracy over the scored rows: positive is over-confident, negative
    under-confident.
    """
    scored = [(c, bool(r["ok"])) for r in rows if (c := signal(r, name, temperature=temperature)) is not None]
    table = []
    total = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [(c, ok) for c, ok in scored if low <= c < high or (index == bins - 1 and c >= high)]
        if not members:
            table.append({"low": low, "high": high, "n": 0, "confidence": None, "accuracy": None})
            continue
        conf = sum(c for c, _ in members) / len(members)
        acc = sum(ok for _, ok in members) / len(members)
        total += len(members) / len(scored) * abs(acc - conf)
        table.append(
            {"low": round(low, 3), "high": round(high, 3), "n": len(members), "confidence": conf, "accuracy": acc}
        )
    mean_conf = sum(c for c, _ in scored) / len(scored) if scored else None
    acc = sum(ok for _, ok in scored) / len(scored) if scored else None
    return {
        "signal": name,
        "temperature": temperature,
        "ece": total if scored else None,
        "scored": len(scored),
        "unscored": len(rows) - len(scored),
        "mean_confidence": mean_conf,
        "accuracy": acc,
        "gap": (mean_conf - acc) if scored and mean_conf is not None and acc is not None else None,
        "direction": None
        if not scored or mean_conf is None or acc is None
        else (
            "calibrated"
            if math.isclose(mean_conf, acc, rel_tol=0.0, abs_tol=1e-9)  # float noise is not miscalibration
            else ("over-confident" if mean_conf > acc else "under-confident")
        ),
        "bins": table,
    }


def high_confidence(rows: list[Row], name: str, threshold: float = 0.9) -> dict[str, Any]:
    """Accuracy among rows whose confidence on ``name`` is at least ``threshold``."""
    members = [r for r in rows if (c := signal(r, name)) is not None and c >= threshold]
    return {"threshold": threshold, "n": len(members), "accuracy": accuracy(members)}


def selective_curve(rows: list[Row], name: str) -> list[dict[str, Any]]:
    """Accuracy against coverage as the threshold falls: for each distinct confidence, automate rows at or above it.

    Rows are automated only when they carry the signal, so failures are never automated but stay in ``items``.
    """
    values = sorted({c for r in rows if (c := signal(r, name)) is not None}, reverse=True)
    curve = []
    for threshold in values:
        automated = [r for r in rows if (c := signal(r, name)) is not None and c >= threshold]
        curve.append(
            {
                "threshold": threshold,
                "automated": len(automated),
                "coverage": len(automated) / len(rows) if rows else 0.0,
                "selective_accuracy": accuracy(automated),
            }
        )
    return curve


def nll(rows: list[Row], temperature: float) -> float | None:
    """Mean negative log probability on the accepted keys, after temperature scaling."""
    losses = []
    for row in rows:
        probabilities = row.get("probabilities")
        if not probabilities:
            continue
        scaled = temperature_scale(probabilities, temperature)
        p = sum(scaled.get(key, 0.0) for key in row["accept"])
        losses.append(-math.log(max(p, _EPS)))
    return sum(losses) / len(losses) if losses else None


def fit_temperature(rows: list[Row], *, steps: int = 60) -> float | None:
    """The temperature minimising NLL on ``rows``: a golden-section search on log T within +-``LOG_T_LIMIT``."""
    if nll(rows, 1.0) is None:
        return None
    lo, hi = -LOG_T_LIMIT, LOG_T_LIMIT
    phi = (math.sqrt(5) - 1) / 2
    a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fa, fb = nll(rows, math.exp(a)), nll(rows, math.exp(b))
    assert fa is not None and fb is not None
    for _ in range(steps):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - phi * (hi - lo)
            fa = nll(rows, math.exp(a))
            assert fa is not None
        else:
            lo, a, fa = a, b, fb
            b = lo + phi * (hi - lo)
            fb = nll(rows, math.exp(b))
            assert fb is not None
    best = math.exp((lo + hi) / 2)
    base, fitted = nll(rows, 1.0), nll(rows, best)
    if base is not None and fitted is not None and fitted >= base - 1e-9:
        return 1.0  # no gain over the unscaled vector (a flat vector, for one): report no rescaling
    return best


def fit_threshold(
    rows: list[Row], name: str, *, target_accuracy: float | None = None, target_coverage: float | None = None
) -> dict[str, Any]:
    """One automation threshold on ``rows``: automate a row when its confidence on ``name`` is >= the threshold.

    - ``target_accuracy``: the lowest threshold whose automated rows reach that accuracy (most coverage). ``None``
      when no threshold reaches it; then nothing is automated.
    - ``target_coverage``: the highest threshold whose coverage is at least the target.
    """
    if (target_accuracy is None) == (target_coverage is None):
        raise ValueError("give exactly one of target_accuracy and target_coverage")
    curve = selective_curve(rows, name)
    chosen: dict[str, Any] | None = None
    rule = ""
    if target_accuracy is not None:
        rule = f"lowest threshold with selective accuracy >= {target_accuracy:g}"
        for point in curve:  # high threshold first
            if point["selective_accuracy"] is not None and point["selective_accuracy"] >= target_accuracy:
                chosen = point
    else:
        assert target_coverage is not None
        rule = f"highest threshold with coverage >= {target_coverage:g}"
        for point in curve:
            if point["coverage"] >= target_coverage:
                chosen = point
                break
    return {
        "signal": name,
        "rule": rule,
        "target_accuracy": target_accuracy,
        "target_coverage": target_coverage,
        "threshold": chosen["threshold"] if chosen else None,
        "fit_automated": chosen["automated"] if chosen else 0,
        "fit_coverage": chosen["coverage"] if chosen else 0.0,
        "fit_selective_accuracy": chosen["selective_accuracy"] if chosen else None,
        "reachable": chosen is not None,
    }


def apply_threshold(rows: list[Row], name: str, threshold: float | None, *, target_accuracy: float | None) -> dict:
    """What the fitted threshold does on ``rows``: coverage, selective accuracy, errors let through, target met."""
    automated = [] if threshold is None else [r for r in rows if (c := signal(r, name)) is not None and c >= threshold]
    wrong = sum(not r["ok"] for r in automated)
    selective = accuracy(automated)
    return {
        "items": len(rows),
        "automated": len(automated),
        "deferred": len(rows) - len(automated),
        "coverage": len(automated) / len(rows) if rows else 0.0,
        "selective_accuracy": selective,
        "automated_errors": wrong,
        "error_rate_among_automated": (wrong / len(automated)) if automated else None,
        "target_met": None
        if target_accuracy is None or not automated or selective is None
        else selective >= target_accuracy,
    }
