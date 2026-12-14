"""The interface every strategy implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import pandas as pd

from bot.config import ConfigError
from bot.data import BAR_LENGTH
from bot.engine.portfolio import Position

# Bars by timeframe, then coin.
Market = dict[str, dict[str, pd.DataFrame]]
# Indicator tables by name: one row per bar open time, one column per coin.
Features = dict[str, pd.DataFrame]


@dataclass(frozen=True)
class Target:
    """Desired holding in one coin, as a fraction of equity. 0 means sell everything."""

    weight: float
    reason: str
    memo: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class View:
    """What a strategy may see when deciding: indicator values as of one closed bar."""

    time: pd.Timestamp  # when the bar closed, i.e. the moment of the decision
    coins: tuple[str, ...]  # coins with a fresh bar and no order in progress
    values: Mapping[str, Mapping[str, float]]
    weights: Mapping[str, float] = field(default_factory=dict)  # holdings as fraction of equity

    def get(self, feature: str, coin: str) -> float:
        """NaN while the indicator lacks history; comparisons with NaN are False."""
        return self.values[feature][coin]


class Strategy(ABC):
    """Indicators are computed in bulk by `prepare`, decisions one bar at a time by `decide`.

    `prepare` must be causal: a row may only depend on bars closed by the end of that row's bar.
    """

    # Baselines are benchmarks, so risk limits don't apply to them.
    is_baseline = False
    # Every parameter the strategy takes. The config must give exactly these.
    PARAMS: ClassVar[frozenset[str]] = frozenset()
    # The two parameters varied together in the validation heatmap.
    KEY_PARAMS: ClassVar[tuple[str, str] | None] = None

    def __init__(self, timeframe: str, coins: tuple[str, ...], params: dict[str, Any]) -> None:
        if params.keys() != self.PARAMS:
            wrong = sorted(params.keys() ^ self.PARAMS)
            raise ConfigError(f"{type(self).__name__}: missing or unknown parameters {wrong}")
        for name, value in params.items():
            if isinstance(value, (int, float)) and not value >= 0:
                raise ConfigError(f"{type(self).__name__}: {name} must not be negative")
        self.timeframe = timeframe
        self.coins = coins
        self.params = params

    def data_needs(self) -> dict[str, tuple[str, ...]]:
        """Bars `prepare` uses, as {timeframe: coins}."""
        return {self.timeframe: self.coins}

    @abstractmethod
    def prepare(self, market: Market) -> Features:
        """Compute indicators from closed bars."""

    @abstractmethod
    def decide(self, view: View, held: Mapping[str, Position]) -> dict[str, Target]:
        """Changes wanted now, most important first. Coins left out are kept as they are."""

    def generate_signals(
        self,
        closed_bars: Market,
        held: Mapping[str, Position],
        weights: Mapping[str, float] | None = None,
    ) -> dict[str, Target]:
        """Targets as of the last bar in `closed_bars`."""
        features = self.prepare(closed_bars)
        own = closed_bars[self.timeframe]
        last = max(bars.index[-1] for coin, bars in own.items() if coin in self.coins)
        coins = tuple(c for c in self.coins if c in own and own[c].index[-1] == last)
        values = {name: table.loc[last].to_dict() for name, table in features.items()}
        view = View(last + BAR_LENGTH[self.timeframe], coins, values, weights or {})
        return self.decide(view, held)


def per_coin(
    bars: dict[str, pd.DataFrame], compute: Callable[[pd.DataFrame], dict[str, pd.Series]]
) -> Features:
    """Run `compute` on each coin's own bars and arrange the results as feature tables."""
    results = {coin: compute(frame) for coin, frame in bars.items()}
    names = next(iter(results.values()))
    return {name: pd.DataFrame({coin: r[name] for coin, r in results.items()}) for name in names}


def known_at_close(
    series: pd.Series, series_timeframe: str, index: pd.DatetimeIndex, timeframe: str
) -> pd.Series:
    """Align a slower series (e.g. daily) to faster bars without looking ahead.

    Each fast bar gets the latest slow value whose bar had closed by the time the fast one did.
    """
    closes = series.index + BAR_LENGTH[series_timeframe]
    position = closes.searchsorted(index + BAR_LENGTH[timeframe], side="right") - 1
    values = series.to_numpy(dtype=float)
    aligned = [values[i] if i >= 0 else float("nan") for i in position]
    return pd.Series(aligned, index=index)
