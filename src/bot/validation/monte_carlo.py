"""Resampling results to see how much was luck of the draw."""

from __future__ import annotations

import numpy as np

PERCENTILES = (5, 25, 50, 75, 95)


def resample_trades(returns: np.ndarray, runs: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Replay the trades in random order, drawing with replacement.

    `returns` are each trade's profit as a fraction of the account when it was opened. Trades are
    compounded one after another, so this ignores that some ran at the same time.
    """
    drawn = rng.choice(returns, size=(runs, len(returns)), replace=True)
    final, worst = _compound(drawn)
    return {"final": final, "drawdown": worst}


def expected_range(
    daily_returns: np.ndarray, days: int, block: int, runs: int, rng: np.random.Generator
) -> dict[str, list[float]]:
    """The range of outcomes to expect over the coming `days`, if the future resembles the past.

    Blocks of consecutive days are drawn, so good and bad streaks survive. Paper trading is
    compared against this. Index 0 is after one day.
    """
    blocks = -(-days // block)
    starts = rng.integers(0, len(daily_returns), size=(runs, blocks))
    picks = (starts[:, :, None] + np.arange(block)) % len(daily_returns)
    paths = np.cumprod(1 + daily_returns[picks.reshape(runs, -1)[:, :days]], axis=1)
    peaks = np.maximum(np.maximum.accumulate(paths, axis=1), 1.0)
    worst = np.maximum.accumulate(1 - paths / peaks, axis=1)
    result = {f"return_p{p}": np.percentile(paths, p, axis=0) - 1 for p in PERCENTILES}
    result["drawdown_p95"] = -np.percentile(worst, 95, axis=0)
    return {name: np.round(values, 5).tolist() for name, values in result.items()}


def _compound(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Final growth and worst drawdown (negative) of each row."""
    equity = np.cumprod(1 + returns, axis=1)
    peaks = np.maximum(np.maximum.accumulate(equity, axis=1), 1.0)
    return equity[:, -1] - 1, (equity / peaks - 1).min(axis=1)
