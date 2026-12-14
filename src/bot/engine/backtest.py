"""Run the engine over stored history."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from bot.config import Config
from bot.data.history import load_history
from bot.engine.engine import Engine, Journal, paper_engine
from bot.reporting.metrics import summarize
from bot.strategies.base import Market, Strategy
from bot.strategies.registry import create


@dataclass(frozen=True)
class Backtest:
    engine: Engine
    journal: Journal

    @property
    def metrics(self) -> dict[str, Any]:
        return summarize(self.journal.curve, self.journal.trades, self.journal.fills)


def load_market(config: Config, root: Path, strategy: Strategy) -> Market:
    """The stored bars a strategy needs."""
    return {
        timeframe: {coin: load_history(config, root, coin, timeframe) for coin in coins}
        for timeframe, coins in strategy.data_needs().items()
    }


def run_backtest(
    config: Config,
    name: str,
    market: Market,
    start: date,
    end: date,
    params: dict[str, Any] | None = None,
    breaker: bool = True,
) -> Backtest:
    """Trade from `start` to `end`, both included. Earlier bars only warm up indicators.

    Nobody resets the drawdown breaker in a backtest, so once tripped the strategy stops buying
    for good. `breaker=False` shows what the strategy would have done without it.
    """
    if not breaker:
        config = dataclasses.replace(
            config, risk=dataclasses.replace(config.risk, max_drawdown_halt=1.0)
        )
    engine = paper_engine(config, create(config, name, params), config.strategies.get(name))
    first = pd.Timestamp(start, tz="UTC")
    after = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    return Backtest(engine, engine.advance(market, start=first, end=after))
