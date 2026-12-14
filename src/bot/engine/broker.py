"""The broker interface and the simulated broker used for backtests and paper trading."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import pandas as pd

from bot.engine.orders import Fill, Order, Rejection, Side
from bot.engine.portfolio import Portfolio


@dataclass(frozen=True)
class MarketRules:
    """What the exchange accepts for one coin."""

    min_notional: float
    quantity_step: float = 1e-8

    def round_down(self, quantity: float) -> float:
        # The nudge stops 0.3 / 0.1 = 2.9999999999999996 from losing a whole step.
        steps = math.floor(quantity / self.quantity_step * (1 + 1e-12))
        return steps * self.quantity_step


class Broker(ABC):
    """Executes orders. The engine submits after a bar closes and collects on the next bar."""

    @abstractmethod
    def submit(self, orders: list[Order]) -> None:
        """Hand over orders. An order id that was already submitted must be ignored."""

    @abstractmethod
    def collect(
        self, time: pd.Timestamp, opens: dict[str, float], portfolio: Portfolio
    ) -> list[Fill | Rejection]:
        """What happened to submitted orders, given the bar that opened at `time`."""

    @abstractmethod
    def pending_coins(self) -> set[str]:
        """Coins with an order whose outcome isn't known yet."""

    @abstractmethod
    def reconcile(self, portfolio: Portfolio) -> list[str]:
        """Differences between our books and the exchange's. Empty means they match."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """State to keep between runs."""

    @abstractmethod
    def restore(self, raw: dict[str, Any]) -> None:
        """Continue from state saved by `to_dict`."""


class PaperBroker(Broker):
    """Fills at the next bar's open, plus slippage and fees. Never at the signal bar's close."""

    def __init__(
        self, taker_fee: float, slippage: float, rules: dict[str, MarketRules]
    ) -> None:
        self.taker_fee = taker_fee
        self.slippage = slippage
        self.rules = rules
        self._pending: list[Order] = []

    def submit(self, orders: list[Order]) -> None:
        known = {order.id for order in self._pending}
        self._pending += [order for order in orders if order.id not in known]

    def pending_coins(self) -> set[str]:
        return {order.coin for order in self._pending}

    def collect(
        self, time: pd.Timestamp, opens: dict[str, float], portfolio: Portfolio
    ) -> list[Fill | Rejection]:
        """Sells go first so their proceeds can pay for buys.

        Orders for a coin with no bar (an exchange outage) wait for its next one.
        """
        if not self._pending:
            return []
        due = [o for o in self._pending if o.coin in opens and o.decided_at <= time]
        self._pending = [o for o in self._pending if o not in due]
        cash = portfolio.cash
        results: list[Fill | Rejection] = []
        for order in sorted(due, key=lambda o: o.side is Side.BUY):
            result = self._execute(order, time, opens[order.coin], cash)
            if isinstance(result, Fill):
                sign = -1 if order.side is Side.BUY else 1
                cash += sign * result.value - result.fee
            results.append(result)
        return results

    def _execute(
        self, order: Order, time: pd.Timestamp, open_price: float, cash: float
    ) -> Fill | Rejection:
        rules = self.rules[order.coin]
        if order.side is Side.BUY:
            price = open_price * (1 + self.slippage)
            quantity = rules.round_down(min(order.spend, cash) / (1 + self.taker_fee) / price)
        else:
            price = open_price * (1 - self.slippage)
            quantity = rules.round_down(order.quantity)
        value = quantity * price
        if value < rules.min_notional:
            # The amount is left out so that repeats of the same problem read the same.
            return Rejection(order, time, f"below the ${rules.min_notional:g} minimum order size")
        return Fill(
            order=order,
            time=time,
            quantity=quantity,
            price=price,
            fee=value * self.taker_fee,
            slippage=quantity * abs(price - open_price),
        )

    def reconcile(self, portfolio: Portfolio) -> list[str]:
        return []

    def to_dict(self) -> dict[str, Any]:
        return {"pending": [order.to_dict() for order in self._pending]}

    def restore(self, raw: dict[str, Any]) -> None:
        self._pending = [Order.from_dict(item) for item in raw["pending"]]
