"""Daily trend-following strategies taken from published research, with standard settings."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd

from bot.engine.portfolio import Position
from bot.strategies.base import Features, Market, Strategy, Target, View, per_coin

LOOKBACKS = (5, 10, 20, 30, 60, 90, 150, 250, 360)
DAYS_PER_YEAR = 365


class Ensemble(Strategy):
    """Many breakout models vote; bigger positions when more agree and prices are calm.

    After Zarattini, Pagani & Barbon (2025), "Catching Crypto Trends". Each model buys at an
    N-day closing high and sells below a stop that trails at the middle of the N-day range.
    Holdings are limited to the `max_coins` with most votes, so that orders in a small account
    stay above the exchange minimum.
    """

    PARAMS = frozenset({"speed", "volatility_days", "target_volatility", "max_coins", "rebalance_band"})
    KEY_PARAMS = ("speed", "volatility_days")

    def prepare(self, market: Market) -> Features:
        p = self.params
        lookbacks = [max(2, round(n * p["speed"])) for n in LOOKBACKS]

        def compute(bars: pd.DataFrame) -> dict[str, pd.Series]:
            close = bars["close"]
            votes = sum(breakout_state(close, n) for n in lookbacks) / len(lookbacks)
            volatility = close.pct_change().rolling(p["volatility_days"]).std()
            return {"votes": votes, "volatility": volatility * math.sqrt(DAYS_PER_YEAR)}

        return per_coin({c: market[self.timeframe][c] for c in self.coins}, compute)

    def decide(self, view: View, held: Mapping[str, Position]) -> dict[str, Target]:
        p = self.params
        wanted = [c for c in view.coins if view.get("votes", c) > 0 and view.get("volatility", c) > 0]
        # One extra vote for coins already held, to avoid swapping back and forth.
        wanted.sort(key=lambda c: -(view.get("votes", c) + (c in held) / len(LOOKBACKS)))
        chosen = wanted[: p["max_coins"]]
        targets = {
            c: Target(0.0, "trend ended" if view.get("votes", c) == 0 else "stronger trends elsewhere")
            for c in view.coins if c in held and c not in chosen
        }
        for coin in chosen:
            votes = view.get("votes", coin)
            share = min(p["target_volatility"] / view.get("volatility", coin), 1.0) / p["max_coins"]
            weight = votes * share
            if abs(weight - view.weights.get(coin, 0.0)) > p["rebalance_band"]:
                targets[coin] = Target(weight, f"{votes * len(LOOKBACKS):.0f} of {len(LOOKBACKS)} trends up")
        return targets


def breakout_state(close: pd.Series, days: int) -> pd.Series:
    """1 while an N-day breakout model is long, otherwise 0."""
    high = close.rolling(days).max().to_numpy()
    middle = (high + close.rolling(days).min().to_numpy()) / 2
    prices, state = close.to_numpy(), np.zeros(len(close))
    stop = None
    for i, price in enumerate(prices):
        if stop is not None:
            stop = max(stop, middle[i])
            if price < stop:
                stop = None
        elif price >= high[i]:
            stop = middle[i]
        state[i] = stop is not None
    return pd.Series(state, index=close.index)


class CoinByCoin(Strategy):
    """Base for strategies that give each coin an equal share and judge it on its own."""

    def _decide(
        self, view: View, held: Mapping[str, Position], enter: str, leave: str, buy: str, sell: str,
        min_hold: pd.Timedelta = pd.Timedelta(0),
    ) -> dict[str, Target]:
        share = 1 / len(self.coins)
        exits = {
            c: Target(0.0, sell) for c in view.coins
            if c in held and view.get(leave, c) == 1 and view.time - held[c].entry_time >= min_hold
        }
        entries = {
            c: Target(share, buy) for c in view.coins if c not in held and view.get(enter, c) == 1
        }
        return exits | entries


class TimeSeriesMomentum(CoinByCoin):
    """Hold a coin while its return over the past month is positive, for at least `hold_days`.

    Han, Kang & Ryu find strong evidence for this in crypto, unlike for ranking coins.
    """

    PARAMS = frozenset({"momentum_days", "hold_days"})
    KEY_PARAMS = ("momentum_days", "hold_days")

    def prepare(self, market: Market) -> Features:
        def compute(bars: pd.DataFrame) -> dict[str, pd.Series]:
            change = bars["close"].pct_change(self.params["momentum_days"])
            return {"rising": (change > 0) * 1.0, "falling": (change <= 0) * 1.0}

        return per_coin({c: market[self.timeframe][c] for c in self.coins}, compute)

    def decide(self, view: View, held: Mapping[str, Position]) -> dict[str, Target]:
        days = self.params["momentum_days"]
        return self._decide(
            view, held, "rising", "falling", f"up over {days} days", f"down over {days} days",
            pd.Timedelta(days=self.params["hold_days"]),
        )


class SlowTrend(CoinByCoin):
    """Hold a coin while it is above its long-term average.

    It must move `band` beyond the average before anything changes, which avoids flip-flopping.
    """

    PARAMS = frozenset({"average_days", "band"})
    KEY_PARAMS = ("average_days", "band")

    def prepare(self, market: Market) -> Features:
        p = self.params

        def compute(bars: pd.DataFrame) -> dict[str, pd.Series]:
            ratio = bars["close"] / bars["close"].rolling(p["average_days"]).mean() - 1
            return {"above": (ratio > p["band"]) * 1.0, "below": (ratio < -p["band"]) * 1.0}

        return per_coin({c: market[self.timeframe][c] for c in self.coins}, compute)

    def decide(self, view: View, held: Mapping[str, Position]) -> dict[str, Target]:
        days = self.params["average_days"]
        return self._decide(
            view, held, "above", "below", f"above {days}-day average", f"below {days}-day average"
        )
