"""meanrev_1h: buy short-term dips in a bull market and sell the bounce."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from bot.config import ConfigError
from bot.engine.portfolio import Position
from bot.strategies import indicators
from bot.strategies.base import (
    Features, Market, Strategy, Target, View, known_at_close, per_coin,
)

REGIME_COIN = "BTC"
ENTRY_RULES = ("bollinger", "rsi", "either")


class MeanReversion(Strategy):
    """Enter when price is stretched below its average: under the lower Bollinger band and/or
    with a very low RSI. Only while BTC's last daily close is above its long-term average.

    Exit on the first of: close back above the average, hard stop, or time limit.
    """

    PARAMS = frozenset(
        {
            "entry", "bb_period", "bb_std", "rsi_period", "rsi_entry", "regime_sma_days",
            "time_stop_hours", "atr_period", "atr_stop_mult", "position_pct",
        }
    )
    KEY_PARAMS = ("rsi_entry", "atr_stop_mult")

    def __init__(self, timeframe, coins, params) -> None:
        super().__init__(timeframe, coins, params)
        if params["entry"] not in ENTRY_RULES:
            raise ConfigError(f"entry must be one of {ENTRY_RULES}")
        self.time_stop = pd.Timedelta(hours=params["time_stop_hours"])

    def data_needs(self) -> dict[str, tuple[str, ...]]:
        return {self.timeframe: self.coins, "1d": (REGIME_COIN,)}

    def prepare(self, market: Market) -> Features:
        p = self.params
        daily = market["1d"][REGIME_COIN]["close"]
        average = daily.rolling(p["regime_sma_days"]).mean()
        bull = (daily > average).astype(float).where(average.notna())

        def compute(bars: pd.DataFrame) -> dict[str, pd.Series]:
            close = bars["close"]
            mean = close.rolling(p["bb_period"]).mean()
            return {
                "close": close,
                "mean": mean,
                "stretch": (close - mean) / close.rolling(p["bb_period"]).std(),
                "rsi": indicators.rsi(close, p["rsi_period"]),
                "atr": indicators.atr(bars, p["atr_period"]),
                "bull": known_at_close(bull, "1d", bars.index, self.timeframe),
            }

        return per_coin({coin: market[self.timeframe][coin] for coin in self.coins}, compute)

    def decide(self, view: View, held: Mapping[str, Position]) -> dict[str, Target]:
        p = self.params
        exits: dict[str, Target] = {}
        entries: list[tuple[float, str, Target]] = []
        for coin in view.coins:
            close, mean = view.get("close", coin), view.get("mean", coin)
            if coin in held:
                position = held[coin]
                stop = position.entry_price - p["atr_stop_mult"] * position.memo["atr"]
                if close > mean:
                    exits[coin] = Target(0.0, "back above average")
                elif close < stop:
                    exits[coin] = Target(0.0, "stop loss")
                elif view.time - position.entry_time >= self.time_stop:
                    exits[coin] = Target(0.0, "time limit")
            elif view.get("bull", coin) == 1 and close < mean and (why := self._signal(view, coin)):
                target = Target(p["position_pct"], why, {"atr": view.get("atr", coin)})
                entries.append((view.get("stretch", coin), coin, target))
        entries.sort(key=lambda entry: entry[0])  # most stretched first
        return exits | {coin: target for _, coin, target in entries}

    def _signal(self, view: View, coin: str) -> str | None:
        rule = self.params["entry"]
        if rule != "rsi" and view.get("stretch", coin) < -self.params["bb_std"]:
            return "below lower Bollinger band"
        if rule != "bollinger" and view.get("rsi", coin) < self.params["rsi_entry"]:
            return "RSI oversold"
        return None
