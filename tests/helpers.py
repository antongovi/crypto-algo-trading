"""Synthetic markets, toy strategies and the look-ahead check shared by engine tests."""

import numpy as np
import pandas as pd

from bot.data import BAR_LENGTH, only_closed
from bot.strategies.base import Strategy, Target, per_coin

COINS = ("BTC", "ETH", "SOL")


def make_market(periods=400, coins=COINS, timeframe="4h", seed=0, volatility=0.02):
    """Random-walk bars whose opens gap away from the previous close, so that filling at the
    wrong price shows up in the results."""
    rng, volumes = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    index = pd.date_range("2024-01-01", periods=periods, freq=BAR_LENGTH[timeframe], tz="UTC")
    index = index.astype("datetime64[ms, UTC]").rename("open_time")
    frames = {}
    for coin in coins:
        close = 100 * np.exp(rng.normal(0, volatility, periods).cumsum())
        open_ = np.r_[100, close[:-1]] * np.exp(rng.normal(0, volatility / 3, periods))
        frames[coin] = pd.DataFrame(
            {
                "open": open_,
                "high": np.maximum(open_, close) * 1.01,
                "low": np.minimum(open_, close) * 0.99,
                "close": close,
                "volume": volumes.lognormal(0, 0.5, periods),
            },
            index=index,
        )
    return {timeframe: frames}


class Scripted(Strategy):
    """Returns pre-set targets: {bar number: {coin: weight}}."""

    def __init__(self, script, coins=COINS, timeframe="4h", baseline=False):
        super().__init__(timeframe, coins, {})
        self.script = script
        self.is_baseline = baseline

    def prepare(self, market):
        number = lambda bars: {"bar": pd.Series(range(len(bars)), index=bars.index, dtype=float)}
        return per_coin(market[self.timeframe], number)

    def decide(self, view, held):
        wanted = self.script.get(int(np.nanmax(list(view.values["bar"].values()))), {})
        return {c: Target(w, "script") for c, w in wanted.items() if c in view.coins}


class Busy(Strategy):
    """Trades constantly on past prices: enters, resizes and exits."""

    def __init__(self, coins=COINS, timeframe="4h"):
        super().__init__(timeframe, coins, {})

    def prepare(self, market):
        def compute(bars):
            change = bars["close"].pct_change(3)
            return {"change": change, "mean": change.rolling(10).mean()}

        return per_coin(market[self.timeframe], compute)

    def decide(self, view, held):
        targets = {}
        for coin in view.coins:
            change, mean = view.get("change", coin), view.get("mean", coin)
            if coin in held and change < mean:
                targets[coin] = Target(0.0, "fell") if change < 0 else Target(0.15, "trim")
            elif change > 0.01:
                targets[coin] = Target(0.3, "rose", {"change": change})
        return targets


class PeeksAtNextClose(Busy):
    """Cheats: uses the following bar's close."""

    def prepare(self, market):
        def compute(bars):
            return {"change": bars["close"].pct_change().shift(-1), "mean": bars["close"] * 0}

        return per_coin(market[self.timeframe], compute)


class NormalisesOnAllData(Busy):
    """Cheats subtly: scales by statistics of the whole series, future included."""

    def prepare(self, market):
        def compute(bars):
            change = bars["close"].pct_change(3)
            return {"change": change / change.std() / 50, "mean": change.rolling(10).mean()}

        return per_coin(market[self.timeframe], compute)


def find_lookahead(make_strategy, market, samples=40, seed=0):
    """First moment at which hiding the future changes the strategy's indicators or its
    decisions. None means no look-ahead was found.

    Values are compared exactly, at random bars plus the last ones.
    """
    strategy = make_strategy()
    frames = market[strategy.timeframe]
    index = sorted(set().union(*(frames[c].index for c in strategy.coins)))
    full = strategy.prepare(market)
    rng = np.random.default_rng(seed)
    picks = sorted({*rng.integers(len(index) // 4, len(index) - 1, samples), len(index) - 2})
    for pick in picks:
        bar = index[pick]
        now = bar + BAR_LENGTH[strategy.timeframe]
        past = {
            timeframe: {coin: only_closed(bars, timeframe, now) for coin, bars in coins.items()}
            for timeframe, coins in market.items()
        }
        seen = make_strategy().prepare(past)
        for name, table in full.items():
            if not table.loc[:bar].equals(seen[name]):
                return now
    return None
