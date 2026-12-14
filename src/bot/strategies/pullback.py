"""pullback_1d: buy sharp daily dips, but only in coins in a long-term uptrend."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from bot.engine.portfolio import Position
from bot.strategies import indicators
from bot.strategies.base import Features, Market, Strategy, Target, View, per_coin


class Pullback(Strategy):
    """Enter when a 2-day RSI is very low while the price is above its long-term average.

    Exit when the price closes above its short average again, or after `max_days`.
    """

    PARAMS = frozenset({"trend_days", "rsi_period", "rsi_entry", "exit_days", "max_days", "position_pct"})
    KEY_PARAMS = ("rsi_entry", "trend_days")

    def prepare(self, market: Market) -> Features:
        p = self.params

        def compute(bars: pd.DataFrame) -> dict[str, pd.Series]:
            close = bars["close"]
            return {
                "close": close,
                "trend": close.rolling(p["trend_days"]).mean(),
                "short": close.rolling(p["exit_days"]).mean(),
                "rsi": indicators.rsi(close, p["rsi_period"]),
            }

        return per_coin({c: market[self.timeframe][c] for c in self.coins}, compute)

    def decide(self, view: View, held: Mapping[str, Position]) -> dict[str, Target]:
        p = self.params
        exits, entries = {}, []
        for coin in view.coins:
            close = view.get("close", coin)
            if coin in held:
                if close > view.get("short", coin):
                    exits[coin] = Target(0.0, "bounced")
                elif view.time - held[coin].entry_time >= pd.Timedelta(days=p["max_days"]):
                    exits[coin] = Target(0.0, "time limit")
            elif close > view.get("trend", coin) and view.get("rsi", coin) < p["rsi_entry"]:
                entries.append(coin)
        entries.sort(key=lambda c: view.get("rsi", c))
        return exits | {c: Target(p["position_pct"], "dip in an uptrend") for c in entries}
