"""Benchmarks that the strategies have to beat."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from bot.engine.portfolio import Position
from bot.strategies.base import Features, Market, Strategy, Target, View


class BuyAndHold(Strategy):
    """Split equity evenly across `coins` and hold.

    Weights are restored once a month, which also invests any new deposit.
    """

    is_baseline = True

    def prepare(self, market: Market) -> Features:
        return {}

    def decide(self, view: View, held: Mapping[str, Position]) -> dict[str, Target]:
        bar_open = view.time - pd.Timedelta(days=1)
        if held and bar_open.day != 1:
            return {}
        share = 1 / len(self.coins)
        return {coin: Target(share, "rebalance" if held else "buy and hold") for coin in view.coins}


class Cash(Strategy):
    """Does nothing. `coins` only provides the calendar."""

    is_baseline = True

    def prepare(self, market: Market) -> Features:
        return {}

    def decide(self, view: View, held: Mapping[str, Position]) -> dict[str, Target]:
        return {}
