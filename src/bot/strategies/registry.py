"""Names used in config, commands and reports, and how to build each strategy."""

from __future__ import annotations

from typing import Any

from bot.config import Config, ConfigError
from bot.strategies.base import Strategy
from bot.strategies.baselines import BuyAndHold, Cash
from bot.strategies.breakout_volume import Squeeze, VolumeMomentum
from bot.strategies.daily_trend import Ensemble, SlowTrend, TimeSeriesMomentum
from bot.strategies.meanrev import MeanReversion
from bot.strategies.pullback import Pullback
from bot.strategies.rotation import Rotation
from bot.strategies.trend import Trend

STRATEGIES: dict[str, type[Strategy]] = {
    "trend_4h": Trend,
    "meanrev_1h": MeanReversion,
    "rotation_1d": Rotation,
    "ensemble_1d": Ensemble,
    "tsmom_1d": TimeSeriesMomentum,
    "slowtrend_1d": SlowTrend,
    "pullback_1d": Pullback,
    "squeeze_1d": Squeeze,
    "volmom_1d": VolumeMomentum,
}
BASELINES = ("btc_hold", "eth_hold", "equal_weight", "cash")


def create(config: Config, name: str, params: dict[str, Any] | None = None) -> Strategy:
    """Build a strategy or baseline. `params` replaces individual configured parameters."""
    coins = config.universe.coins
    if name == "btc_hold":
        return BuyAndHold("1d", ("BTC",), {})
    if name == "eth_hold":
        return BuyAndHold("1d", ("ETH",), {})
    if name == "equal_weight":
        return BuyAndHold("1d", coins, {})
    if name == "cash":
        return Cash("1d", ("BTC",), {})
    if name not in STRATEGIES or name not in config.strategies:
        raise ConfigError(f"unknown strategy '{name}'; have {[*config.strategies, *BASELINES]}")
    settings = config.strategies[name]
    return STRATEGIES[name](settings.timeframe, coins, {**settings.params, **(params or {})})
