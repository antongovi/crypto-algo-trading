"""Settings near the chosen ones. A real edge shouldn't vanish when they move a little."""

from __future__ import annotations

from typing import Any

import numpy as np


def scaled(value: float, factor: float) -> float:
    """Whole numbers stay whole, and at least 1."""
    if isinstance(value, int):
        return max(1, round(value * factor))
    return value * factor


def adjustable(params: dict[str, Any]) -> list[str]:
    return [k for k, v in params.items() if isinstance(v, (int, float)) and v != 0]


def one_at_a_time(params: dict[str, Any], steps: list[float]) -> list[tuple[str, float, dict]]:
    """(parameter, factor, changed parameters), skipping changes that round to nothing."""
    factors = sorted([1 - s for s in steps] + [1 + s for s in steps])
    changes = [(k, f, scaled(params[k], f)) for k in adjustable(params) for f in factors]
    return [(k, f, {k: value}) for k, f, value in changes if value != params[k]]


def all_at_once(
    params: dict[str, Any], largest: float, runs: int, rng: np.random.Generator
) -> list[dict]:
    """Every parameter moved by its own random amount."""
    names = adjustable(params)
    factors = rng.uniform(1 - largest, 1 + largest, size=(runs, len(names)))
    return [{k: scaled(params[k], f) for k, f in zip(names, row.tolist())} for row in factors]


def grid(params: dict[str, Any], pair: tuple[str, str], steps: list[float]) -> tuple[list, list]:
    """Values of two parameters for a heatmap, without repeats."""
    factors = sorted([1.0] + [1 - s for s in steps] + [1 + s for s in steps])
    first, second = (sorted({scaled(params[name], f) for f in factors}) for name in pair)
    return first, second
