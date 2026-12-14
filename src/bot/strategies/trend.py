"""trend_4h: buy breakouts in an uptrend, let winners run, cut losers with a trailing stop."""

from __future__ import annotations

from collections.abc import Mapping

from bot.engine.portfolio import Position
from bot.strategies import indicators
from bot.strategies.base import Features, Market, Strategy, Target, View, per_coin


class Trend(Strategy):
    """Enter when the close breaks the prior N-bar high and is above its EMA.

    Exit when the close falls below the prior M-bar low, or below the highest close since entry
    minus a multiple of the ATR at entry. Size so that hitting the initial stop loses about
    `risk_per_trade` of equity.
    """

    PARAMS = frozenset(
        {
            "donchian_entry", "donchian_exit", "ema_period", "atr_period", "atr_stop_mult",
            "risk_per_trade", "max_position_pct",
        }
    )
    KEY_PARAMS = ("donchian_entry", "atr_stop_mult")

    def prepare(self, market: Market) -> Features:
        p = self.params
        return per_coin(
            {coin: market[self.timeframe][coin] for coin in self.coins},
            lambda bars: {
                "close": bars["close"],
                "high": indicators.prior_high(bars, p["donchian_entry"]),
                "low": indicators.prior_low(bars, p["donchian_exit"]),
                "ema": indicators.ema(bars["close"], p["ema_period"]),
                "atr": indicators.atr(bars, p["atr_period"]),
            },
        )

    def decide(self, view: View, held: Mapping[str, Position]) -> dict[str, Target]:
        p = self.params
        exits: dict[str, Target] = {}
        entries: list[tuple[float, str, Target]] = []
        for coin in view.coins:
            close = view.get("close", coin)
            if coin in held:
                position = held[coin]
                stop = position.highest_close - p["atr_stop_mult"] * position.memo["atr"]
                if close < stop:
                    exits[coin] = Target(0.0, "trailing stop")
                elif close < view.get("low", coin):
                    exits[coin] = Target(0.0, f"below {p['donchian_exit']}-bar low")
            elif close > view.get("high", coin) and close > view.get("ema", coin):
                atr = view.get("atr", coin)
                stop_distance = p["atr_stop_mult"] * atr / close
                weight = min(p["risk_per_trade"] / stop_distance, p["max_position_pct"])
                target = Target(weight, f"above {p['donchian_entry']}-bar high", {"atr": atr})
                entries.append(((close - view.get("high", coin)) / atr, coin, target))
        # If there isn't room for every breakout, take the strongest.
        entries.sort(key=lambda entry: -entry[0])
        return exits | {coin: target for _, coin, target in entries}
