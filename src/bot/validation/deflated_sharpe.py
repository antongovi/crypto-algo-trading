"""Correct a Sharpe ratio for luck, track-record length and the number of variants tried.

Bailey & López de Prado (2014), "The Deflated Sharpe Ratio".
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

from bot.reporting.metrics import DAYS_PER_YEAR

EULER = 0.5772156649


def best_by_luck(trials: int, variance: float) -> float:
    """Sharpe expected from the best of `trials` worthless strategies."""
    if trials < 2:
        return 0.0
    z = NormalDist().inv_cdf
    return math.sqrt(variance) * (
        (1 - EULER) * z(1 - 1 / trials) + EULER * z(1 - 1 / (trials * math.e))
    )


def deflated_sharpe(daily_returns: np.ndarray, trial_sharpes: list[float]) -> dict[str, float]:
    """Probability that the true Sharpe is above what luck alone would give.

    `trial_sharpes` holds the annualised Sharpe of every variant tried, this one included.
    """
    count = len(daily_returns)
    deviation = daily_returns.std(ddof=1)
    trials = max(len(trial_sharpes), 1)
    if deviation == 0:
        return {"probability": 0.0, "luck_sharpe": 0.0, "trials": trials}
    sharpe = daily_returns.mean() / deviation
    standard = (daily_returns - daily_returns.mean()) / daily_returns.std()
    skew, kurtosis = (standard**3).mean(), (standard**4).mean()

    # With few trials their spread is a poor estimate, so never assume less than the sampling
    # error that Sharpe ratios of worthless strategies would show anyway.
    spread = np.var(np.array(trial_sharpes) / math.sqrt(DAYS_PER_YEAR), ddof=1) if trials > 1 else 0
    luck = best_by_luck(trials, max(float(spread), 1 / (count - 1)))
    error = math.sqrt(max(1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2, 1e-12))
    score = (sharpe - luck) * math.sqrt(count - 1) / error
    return {
        "probability": NormalDist().cdf(score),
        "luck_sharpe": luck * math.sqrt(DAYS_PER_YEAR),
        "trials": trials,
    }
