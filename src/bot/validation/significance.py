"""Are the entries better timed than random ones in the same coins?

The whole trade schedule is slid to a random starting point, again and again. Each random set
therefore has the same number of trades, the same coins, the same holding periods and the same
overlap between trades as the real one. Only the timing differs. Because the coins are the
same, hindsight in choosing them helps the random sets just as much.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

MIN_TRADES = 10


@dataclass(frozen=True)
class Holding:
    """One trade's position in the price table. Open positions end at the last bar."""

    coin: int
    entry: int
    exit: int


def entry_test(
    opens: pd.DataFrame, holdings: list[Holding], eligible: np.ndarray, sets: int,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """Compare the average trade with randomly timed ones. None with too few trades.

    `eligible` lists the bars at which entries count, e.g. those of one market regime. Real
    entries elsewhere are ignored and random ones stay within it.
    """
    rank = {bar: i for i, bar in enumerate(eligible.tolist())}
    chosen = [h for h in holdings if h.entry in rank]
    if len(chosen) < MIN_TRADES:
        return None
    prices = np.log(opens.ffill().to_numpy())
    coins = np.array([h.coin for h in chosen])
    ranks = np.array([rank[h.entry] for h in chosen])
    lengths = np.array([h.exit - h.entry for h in chosen])

    def average_return(offsets: np.ndarray) -> np.ndarray:
        entries = eligible[(ranks + offsets[:, None]) % len(eligible)]
        exits = np.minimum(entries + lengths, len(prices) - 1)
        return (prices[exits, coins] - prices[entries, coins]).mean(axis=1)

    actual = float(average_return(np.array([0]))[0])
    possible = np.arange(1, len(eligible))
    offsets = rng.choice(possible, size=min(sets, len(possible)), replace=False)
    random = average_return(offsets)
    return {
        "trades": len(chosen),
        "actual": actual,
        "random": random,
        "p_value": float((1 + (random >= actual).sum()) / (1 + len(random))),
    }
