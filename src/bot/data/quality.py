"""Data quality checks. Problems are reported, never repaired: gaps stay gaps."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from bot.data import BAR_LENGTH, COLUMNS

# A move is an outlier when it is both large outright and extreme for recent volatility.
OUTLIER_MIN_MOVE = 0.10
OUTLIER_VS_TYPICAL = 20
OUTLIER_WINDOW = 500


def check(bars: pd.DataFrame, timeframe: str) -> dict[str, Any]:
    """Check one series.

    `errors` make the data unusable (corrupt rows). `gaps`, `outliers` and `zero_volume` can be
    real market events, such as exchange outages and crashes, so they are for review.
    """
    if bars.empty:
        return {"bars": 0, "errors": {"empty": 1}}
    prices = bars[COLUMNS[:4]]
    body_high, body_low = prices[["open", "close"]].max(axis=1), prices[["open", "close"]].min(axis=1)
    counts = {
        "duplicates": bars.index.duplicated().sum(),
        "unsorted": (np.diff(bars.index.asi8) < 0).sum(),
        "misaligned": (bars.index != bars.index.floor(BAR_LENGTH[timeframe])).sum(),
        "missing_values": bars.isna().any(axis=1).sum(),
        "non_positive_prices": (prices <= 0).any(axis=1).sum(),
        "negative_volume": (bars["volume"] < 0).sum(),
        "impossible_candles": ((bars["high"] < body_high) | (bars["low"] > body_low)).sum(),
    }
    expected = pd.date_range(bars.index.min(), bars.index.max(), freq=BAR_LENGTH[timeframe])
    gaps = find_gaps(bars, timeframe)
    return {
        "first": bars.index.min().isoformat(),
        "last": bars.index.max().isoformat(),
        "bars": len(bars),
        "coverage_pct": round(100 * bars.index.nunique() / len(expected), 3),
        "missing_bars": sum(gap["missing_bars"] for gap in gaps),
        "gaps": gaps,
        "zero_volume": int((bars["volume"] == 0).sum()),
        "outliers": find_outliers(bars),
        "errors": {name: int(count) for name, count in counts.items() if count},
    }


def find_gaps(bars: pd.DataFrame, timeframe: str) -> list[dict[str, Any]]:
    """Runs of missing bars, as the first missing bar and how many are missing."""
    step = BAR_LENGTH[timeframe]
    times = bars.index.unique().sort_values()
    jumps = times[1:] - times[:-1]
    return [
        {"from": (times[i] + step).isoformat(), "missing_bars": int(jumps[i] / step) - 1}
        for i in np.flatnonzero(jumps > step)
    ]


def find_outliers(bars: pd.DataFrame) -> list[dict[str, Any]]:
    """Closes or wicks that moved abnormally far from the previous close."""
    previous = bars["close"].shift()
    moves = np.log(bars[["high", "low", "close"]].div(previous, axis=0).where(lambda x: x > 0))
    largest = moves.abs().max(axis=1)
    # Shifted so that a bar is judged only against the bars before it.
    typical = moves["close"].abs().rolling(OUTLIER_WINDOW, min_periods=50).median().shift()
    flagged = (largest > OUTLIER_MIN_MOVE) & (largest > OUTLIER_VS_TYPICAL * typical)
    return [
        {
            "time": time.isoformat(),
            "low_pct": round(100 * np.expm1(moves.at[time, "low"]), 1),
            "high_pct": round(100 * np.expm1(moves.at[time, "high"]), 1),
            "close_pct": round(100 * np.expm1(moves.at[time, "close"]), 1),
        }
        for time in bars.index[flagged]
    ]


def compare_timeframes(hourly: pd.DataFrame, coarse: pd.DataFrame, timeframe: str) -> int:
    """How many `timeframe` bars disagree with the hourly bars they are made of.

    Only bars with every hour present are compared.
    """
    per_bar = int(BAR_LENGTH[timeframe] / BAR_LENGTH["1h"])
    groups = hourly.resample(BAR_LENGTH[timeframe])
    rebuilt = groups.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    rebuilt = rebuilt[groups.size() == per_bar]
    both = rebuilt.index.intersection(coarse.index)
    same = np.isclose(rebuilt.loc[both], coarse.loc[both, rebuilt.columns], rtol=1e-9, atol=0)
    return int((~same.all(axis=1)).sum())
