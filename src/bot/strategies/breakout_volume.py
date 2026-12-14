"""Two ideas tested on 2026-12-14, with rules and settings fixed before the first run."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from bot.engine.portfolio import Position
from bot.strategies.base import Features, Market, Strategy, Target, View, per_coin
from bot.strategies.daily_trend import CoinByCoin


class Squeeze(Strategy):
    """Buy a breakout that follows an unusually quiet period.

    Quiet: volatility the day before was within the lowest `quiet_share` of the past
    `quiet_days`. Breakout: a close above the upper Bollinger band. Exit: a close below the
    middle band.
    """

    PARAMS = frozenset({"band_days", "band_width", "quiet_days", "quiet_share", "position_pct"})
    KEY_PARAMS = ("band_days", "quiet_share")

    def prepare(self, market: Market) -> Features:
        p = self.params

        def compute(bars: pd.DataFrame) -> dict[str, pd.Series]:
            close = bars["close"]
            middle = close.rolling(p["band_days"]).mean()
            deviation = close.rolling(p["band_days"]).std()
            rank = (deviation / middle).rolling(p["quiet_days"]).rank(pct=True).shift()
            strength = (close - middle) / deviation
            return {
                "strength": strength,
                "enter": ((rank <= p["quiet_share"]) & (strength > p["band_width"])) * 1.0,
                "leave": (close < middle) * 1.0,
            }

        return per_coin({c: market[self.timeframe][c] for c in self.coins}, compute)

    def decide(self, view: View, held: Mapping[str, Position]) -> dict[str, Target]:
        exits = {
            c: Target(0.0, "back below its average") for c in view.coins
            if c in held and view.get("leave", c) == 1
        }
        entries = [c for c in view.coins if c not in held and view.get("enter", c) == 1]
        entries.sort(key=lambda c: -view.get("strength", c))
        share = self.params["position_pct"]
        return exits | {c: Target(share, "breakout after a quiet period") for c in entries}


class VolumeMomentum(CoinByCoin):
    """Buy a rising coin only if its trading volume is rising too. Hold while the price rises."""

    PARAMS = frozenset({"momentum_days", "volume_days", "volume_base_days"})
    KEY_PARAMS = ("momentum_days", "volume_days")

    def prepare(self, market: Market) -> Features:
        p = self.params

        def compute(bars: pd.DataFrame) -> dict[str, pd.Series]:
            change = bars["close"].pct_change(p["momentum_days"])
            recent = bars["volume"].rolling(p["volume_days"]).mean()
            usual = bars["volume"].rolling(p["volume_base_days"]).mean()
            return {
                "enter": ((change > 0) & (recent > usual)) * 1.0,
                "leave": (change <= 0) * 1.0,
            }

        return per_coin({c: market[self.timeframe][c] for c in self.coins}, compute)

    def decide(self, view: View, held: Mapping[str, Position]) -> dict[str, Target]:
        days = self.params["momentum_days"]
        return self._decide(
            view, held, "enter", "leave", f"up over {days} days on rising volume",
            f"down over {days} days",
        )
