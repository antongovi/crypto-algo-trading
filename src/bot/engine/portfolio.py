"""Cash, positions and fund-style performance accounting for one strategy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from bot.engine.orders import Fill, Side

# Relative size of differences that are only floating-point rounding.
DUST = 1e-9


@dataclass
class Position:
    """An open holding plus everything needed to report it once closed."""

    coin: str
    entry_time: pd.Timestamp
    entry_reason: str
    memo: dict[str, float] = field(default_factory=dict)  # strategy's own notes, e.g. a stop
    quantity: float = 0.0
    highest_close: float = 0.0
    bought_quantity: float = 0.0
    bought_value: float = 0.0
    sold_value: float = 0.0
    fees: float = 0.0
    slippage: float = 0.0

    @property
    def entry_price(self) -> float:
        return self.bought_value / self.bought_quantity


@dataclass(frozen=True)
class ClosedTrade:
    """A position from first buy to final sell. Dollar amounts; `pnl` is after all costs."""

    coin: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    quantity: float
    bought_value: float
    sold_value: float
    fees: float
    slippage: float
    entry_reason: str
    exit_reason: str

    @property
    def pnl(self) -> float:
        return self.sold_value - self.bought_value - self.fees

    @property
    def pnl_before_costs(self) -> float:
        return self.pnl + self.fees + self.slippage

    @property
    def return_pct(self) -> float:
        return self.pnl / self.bought_value


class Portfolio:
    """Performance is tracked like a fund: deposits buy units at the current value per unit.

    So `nav` (value per unit, starting at 1) moves only with results, never with deposits.
    """

    def __init__(self) -> None:
        self.cash = 0.0
        self.units = 0.0
        self.contributed = 0.0
        self.positions: dict[str, Position] = {}
        self.prices: dict[str, float] = {}

    def position_value(self, coin: str) -> float:
        position = self.positions.get(coin)
        return position.quantity * self.prices[coin] if position else 0.0

    @property
    def invested(self) -> float:
        return sum(self.position_value(coin) for coin in self.positions)

    @property
    def equity(self) -> float:
        return self.cash + self.invested

    @property
    def nav(self) -> float:
        return self.equity / self.units if self.units else 1.0

    def deposit(self, amount: float) -> None:
        self.units += amount / self.nav
        self.cash += amount
        self.contributed += amount

    def set_prices(self, prices: dict[str, float]) -> None:
        """Revalue holdings. Coins without a new price keep their last one."""
        self.prices.update(prices)

    def record_closes(self, closes: dict[str, float]) -> None:
        self.set_prices(closes)
        for coin, position in self.positions.items():
            if coin in closes:
                position.highest_close = max(position.highest_close, closes[coin])

    def apply(self, fill: Fill) -> ClosedTrade | None:
        """Book a fill. Returns the finished trade if it closed the position."""
        coin = fill.order.coin
        position = self.positions.get(coin)
        if fill.order.side is Side.BUY:
            cost = fill.value + fill.fee
            if cost > self.cash * (1 + DUST):
                raise ValueError(f"buying {coin} costs {cost} but only {self.cash} is available")
            if position is None:
                position = Position(coin, fill.time, fill.order.reason, dict(fill.order.memo))
                self.positions[coin] = position
                self.prices.setdefault(coin, fill.price)
            self.cash = max(self.cash - cost, 0.0)
            position.quantity += fill.quantity
            position.bought_quantity += fill.quantity
            position.bought_value += fill.value
        else:
            if position is None or fill.quantity > position.quantity * (1 + DUST):
                raise ValueError(f"selling {fill.quantity} {coin} that isn't held")
            self.cash += fill.value - fill.fee
            position.quantity -= fill.quantity
            position.sold_value += fill.value
        position.fees += fill.fee
        position.slippage += fill.slippage

        if position.quantity > position.bought_quantity * DUST:
            return None
        del self.positions[coin]
        return ClosedTrade(
            coin=coin,
            entry_time=position.entry_time,
            exit_time=fill.time,
            quantity=position.bought_quantity,
            bought_value=position.bought_value,
            sold_value=position.sold_value,
            fees=position.fees,
            slippage=position.slippage,
            entry_reason=position.entry_reason,
            exit_reason=fill.order.reason,
        )

    def to_dict(self) -> dict[str, Any]:
        positions = [
            {**asdict(p), "entry_time": p.entry_time.isoformat()} for p in self.positions.values()
        ]
        return {
            "cash": self.cash,
            "units": self.units,
            "contributed": self.contributed,
            "prices": self.prices,
            "positions": positions,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Portfolio:
        portfolio = cls()
        portfolio.cash = raw["cash"]
        portfolio.units = raw["units"]
        portfolio.contributed = raw["contributed"]
        portfolio.prices = dict(raw["prices"])
        for item in raw["positions"]:
            position = Position(**{**item, "entry_time": pd.Timestamp(item["entry_time"])})
            portfolio.positions[position.coin] = position
        return portfolio
