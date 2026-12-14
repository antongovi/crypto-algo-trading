"""rotation_1d: hold the few coins with the best risk-adjusted momentum, or cash."""

from __future__ import annotations

from collections.abc import Mapping

from bot.engine.portfolio import Position
from bot.strategies.base import Features, Market, Strategy, Target, View, per_coin


class Rotation(Strategy):
    """Rank coins by return over the lookback divided by volatility.

    Each of the `top_n` slots gets an equal share of equity. A slot with no coin whose own
    return is above `min_momentum` stays in cash. A held coin keeps its slot until it drops more
    than `rank_buffer` places below the cut-off, which avoids swapping on small rank changes.

    `invested` is the share of equity split over the slots; the rest always stays in cash. With
    `regime_sma_days` above 0, everything is sold while BTC is below its average of that length.
    """

    PARAMS = frozenset(
        {"momentum_days", "volatility_days", "top_n", "rank_buffer", "min_momentum",
         "rebalance_band", "invested", "regime_sma_days"}
    )
    KEY_PARAMS = ("momentum_days", "volatility_days")

    def prepare(self, market: Market) -> Features:
        p = self.params

        def compute(bars):
            momentum = bars["close"].pct_change(p["momentum_days"])
            volatility = bars["close"].pct_change().rolling(p["volatility_days"]).std()
            return {"momentum": momentum, "score": momentum / volatility, "allowed": allowed}

        btc = market[self.timeframe]["BTC"]["close"]
        if p["regime_sma_days"]:
            allowed = (btc > btc.rolling(p["regime_sma_days"]).mean()).astype(float)
        else:
            allowed = btc * 0 + 1
        return per_coin({coin: market[self.timeframe][coin] for coin in self.coins}, compute)

    def decide(self, view: View, held: Mapping[str, Position]) -> dict[str, Target]:
        p = self.params
        # Without every coin present (an outage), ranks would be wrong. Wait a day.
        if set(view.coins) != set(self.coins):
            return {}
        if view.get("allowed", "BTC") != 1:
            return {coin: Target(0.0, "BTC below its long-term average") for coin in held}
        rising = [c for c in view.coins if view.get("momentum", c) > p["min_momentum"]]
        ranked = sorted(rising, key=lambda c: -view.get("score", c))
        keep = [c for c in ranked[: p["top_n"] + p["rank_buffer"]] if c in held]
        new = [c for c in ranked[: p["top_n"]] if c not in held]
        chosen = (keep + new)[: p["top_n"]]

        targets = {c: Target(0.0, self._why_out(c, rising)) for c in held if c not in chosen}
        share = p["invested"] / p["top_n"]
        for coin in chosen:
            if coin not in held:
                targets[coin] = Target(share, f"momentum rank {ranked.index(coin) + 1}")
            elif abs(view.weights.get(coin, 0.0) - share) > p["rebalance_band"]:
                targets[coin] = Target(share, "rebalance")
        return targets

    @staticmethod
    def _why_out(coin: str, rising: list[str]) -> str:
        return "overtaken by stronger coins" if coin in rising else "momentum turned negative"
