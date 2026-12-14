"""The bar loop shared by backtest, paper and live trading.

For the bar opening at time t, in order:
1. scheduled deposits arrive;
2. orders decided at the previous close fill at this bar's open;
3. the bar closes: holdings are revalued and risk limits checked;
4. the strategy decides, and orders go to the broker for the next bar.

Each bar is processed exactly once. The last processed bar is part of the saved state, so a run
can be repeated, or resumed after missed bars, with the same outcome.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from bot.config import Account, Config, Deposits, Mode, StrategyConfig
from bot.data import BAR_LENGTH
from bot.engine.broker import Broker, MarketRules, PaperBroker
from bot.engine.orders import Fill, Order, Side
from bot.engine.portfolio import ClosedTrade, Portfolio
from bot.engine.risk import PortfolioLimits, RiskManager
from bot.strategies.base import Market, Strategy, Target, View

CURVE_COLUMNS = ["time", "equity", "nav", "cash", "contributed"]


@dataclass(frozen=True)
class Event:
    """Something worth telling a human. `alert` marks tripped safety limits."""

    time: pd.Timestamp
    text: str
    coin: str | None = None
    alert: bool = False


@dataclass
class Journal:
    """Everything that happened during one `advance` call."""

    curve_rows: list[tuple] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    trades: list[ClosedTrade] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)

    @property
    def curve(self) -> pd.DataFrame:
        """Account value at each bar close."""
        return pd.DataFrame(self.curve_rows, columns=CURVE_COLUMNS).set_index("time")


class Engine:
    """Runs one strategy on its own isolated account."""

    def __init__(
        self, strategy: Strategy, broker: Broker, account: Account, risk: RiskManager | None
    ) -> None:
        self.strategy = strategy
        self.broker = broker
        self.deposits = account.deposits
        self.risk = risk
        self.portfolio = Portfolio()
        self.portfolio.deposit(account.initial_cash_usd)
        self.last_bar: pd.Timestamp | None = None
        # Last refusal per coin, so that a condition lasting 1,000 bars is reported once.
        self._refused: dict[str, str] = {}

    def advance(
        self, market: Market, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None
    ) -> Journal:
        """Process every bar not yet processed.

        `market` must hold only closed bars. Bars opening before `start` are used for
        indicators but not traded; bars opening at or after `end` are ignored.
        """
        coins = self.strategy.coins
        frames = {c: market[self.strategy.timeframe][c] for c in coins}
        times = pd.DatetimeIndex(sorted(set().union(*(f.index for f in frames.values()))))
        opens, closes = (
            np.column_stack([frames[c][column].reindex(times).to_numpy() for c in coins])
            for column in ("open", "close")
        )
        features = {
            name: table.reindex(index=times, columns=list(coins)).to_numpy(dtype=float)
            for name, table in self.strategy.prepare(market).items()
        }

        first = times.searchsorted(start) if start is not None else 0
        if self.last_bar is not None:
            first = max(first, times.searchsorted(self.last_bar, side="right"))
        last = times.searchsorted(end) if end is not None else len(times)

        journal = Journal()
        for i in range(first, last):
            values = {n: dict(zip(coins, table[i].tolist())) for n, table in features.items()}
            self._step(times[i], _present(coins, opens[i]), _present(coins, closes[i]), values, journal)
        return journal

    def _step(
        self,
        bar_open: pd.Timestamp,
        opens: dict[str, float],
        closes: dict[str, float],
        values: dict[str, dict[str, float]],
        journal: Journal,
    ) -> None:
        portfolio = self.portfolio
        portfolio.set_prices(opens)
        for _ in range(deposits_due(self.deposits, self.last_bar, bar_open)):
            portfolio.deposit(self.deposits.amount_usd)
            journal.events.append(Event(bar_open, f"deposit of ${self.deposits.amount_usd:g}"))

        for result in self.broker.collect(bar_open, opens, portfolio):
            if isinstance(result, Fill):
                self._refused.pop(result.order.coin, None)
                journal.fills.append(result)
                if trade := portfolio.apply(result):
                    journal.trades.append(trade)
            else:
                self._refuse(journal, bar_open, result.order.coin, result.order.side, result.why)

        portfolio.record_closes(closes)
        closed_at = bar_open + BAR_LENGTH[self.strategy.timeframe]
        if self.risk:
            for alert in self.risk.on_close(bar_open, portfolio.nav):
                journal.events.append(Event(closed_at, alert, alert=True))

        busy = self.broker.pending_coins()
        equity = portfolio.equity
        weights = {c: portfolio.position_value(c) / equity for c in portfolio.positions}
        view = View(closed_at, tuple(c for c in closes if c not in busy), values, weights)
        targets = self.strategy.decide(view, portfolio.positions)
        if unexpected := targets.keys() - set(view.coins):
            raise ValueError(f"strategy decided on coins it can't trade now: {unexpected}")
        self.broker.submit(self._orders(targets, closed_at, journal))

        self.last_bar = bar_open
        journal.curve_rows.append(
            (closed_at, portfolio.equity, portfolio.nav, portfolio.cash, portfolio.contributed)
        )

    def _orders(
        self, targets: dict[str, Target], now: pd.Timestamp, journal: Journal
    ) -> list[Order]:
        """Turn targets into orders, applying portfolio and hard limits to buys."""
        portfolio, equity = self.portfolio, self.portfolio.equity
        orders: list[Order] = []
        # Position values as they will be once these orders fill.
        planned = {coin: portfolio.position_value(coin) for coin in portfolio.positions}

        def order(coin: str, side: Side, target: Target, **size: float) -> Order:
            id_ = f"{now.isoformat()}:{coin}:{side}"
            return Order(id_, coin, side, now, target.reason, memo=target.memo, **size)

        for coin, target in targets.items():
            value = planned.get(coin, 0.0)
            wanted = target.weight * equity
            if wanted >= value:
                continue
            held = portfolio.positions[coin].quantity
            quantity = held if target.weight == 0 else held * (1 - wanted / value)
            sell = order(coin, Side.SELL, target, quantity=quantity)
            if self.risk:
                self.risk.check(sell, equity)
            orders.append(sell)
            planned[coin] = wanted
            if target.weight == 0:
                del planned[coin]

        for coin, target in targets.items():
            spend = target.weight * equity - planned.get(coin, 0.0)
            if target.weight == 0 or spend <= 0:
                continue
            if self.risk:
                if why := self.risk.buying_blocked():
                    self._refuse(journal, now, coin, Side.BUY, why)
                    continue
                limits = self.risk.limits
                if coin not in planned and len(planned) >= limits.max_positions:
                    self._refuse(journal, now, coin, Side.BUY, "already at the maximum positions")
                    continue
                spend = min(spend, limits.max_exposure * equity - sum(planned.values()))
                if spend <= 0:
                    self._refuse(journal, now, coin, Side.BUY, "already at the maximum exposure")
                    continue
            buy = order(coin, Side.BUY, target, spend=spend)
            if self.risk and (alert := self.risk.check(buy, equity)):
                journal.events.append(Event(now, alert, coin, alert=True))
                continue
            orders.append(buy)
            planned[coin] = planned.get(coin, 0.0) + spend
        return orders

    def _refuse(
        self, journal: Journal, time: pd.Timestamp, coin: str, side: Side, why: str
    ) -> None:
        text = f"{side} skipped: {why}"
        if self._refused.get(coin) != text:
            self._refused[coin] = text
            journal.events.append(Event(time, text, coin))

    def to_dict(self) -> dict[str, Any]:
        """Complete state, JSON-safe. `restore` on a fresh engine continues exactly from here."""
        return {
            "last_bar": self.last_bar.isoformat() if self.last_bar is not None else None,
            "portfolio": self.portfolio.to_dict(),
            "broker": self.broker.to_dict(),
            "risk": self.risk.to_dict() if self.risk else None,
            "refused": self._refused,
        }

    def restore(self, raw: dict[str, Any]) -> None:
        self.last_bar = pd.Timestamp(raw["last_bar"]) if raw["last_bar"] else None
        self.portfolio = Portfolio.from_dict(raw["portfolio"])
        self.broker.restore(raw["broker"])
        if self.risk:
            self.risk.restore(raw["risk"])
        self._refused = dict(raw["refused"])


def _present(coins: tuple[str, ...], prices: np.ndarray) -> dict[str, float]:
    return {coin: price for coin, price in zip(coins, prices.tolist()) if price == price}


def deposits_due(deposits: Deposits, previous: pd.Timestamp | None, now: pd.Timestamp) -> int:
    """Scheduled deposit dates after the `previous` bar, up to and including `now`."""
    if not deposits.enabled or previous is None:
        return 0

    def count(time: pd.Timestamp) -> int:
        return time.year * 12 + time.month - (time.day < deposits.day_of_month)

    return count(now) - count(previous)


def paper_engine(config: Config, strategy: Strategy, settings: StrategyConfig | None) -> Engine:
    """Engine with simulated fills. `settings` is None for baselines, which have no limits."""
    costs = config.costs
    rules = {coin: MarketRules(costs.min_order_notional_usd) for coin in strategy.coins}
    risk = None
    if not strategy.is_baseline:
        if settings is None:
            raise ValueError("only baselines may run without risk limits")
        limits = PortfolioLimits(settings.max_positions, settings.max_exposure)
        risk = RiskManager(config.risk, limits, config.universe.coins, Mode.PAPER)
    broker = PaperBroker(costs.taker_fee, costs.slippage, rules)
    return Engine(strategy, broker, config.account, risk)
