"""Messages between the engine and a broker."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

import pandas as pd


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True)
class Order:
    """A market order. Buys say how much cash to spend (fee included), sells how much to sell.

    The id is built from the decision it came from, so re-submitting the same decision can be
    recognised as a duplicate.
    """

    id: str
    coin: str
    side: Side
    decided_at: pd.Timestamp
    reason: str
    spend: float = 0.0
    quantity: float = 0.0
    memo: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "decided_at": self.decided_at.isoformat()}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Order:
        decided_at = pd.Timestamp(raw["decided_at"])
        return cls(**{**raw, "side": Side(raw["side"]), "decided_at": decided_at})


@dataclass(frozen=True)
class Fill:
    """An executed order, or part of one."""

    order: Order
    time: pd.Timestamp
    quantity: float
    price: float  # actually paid or received, slippage included
    fee: float
    slippage: float  # cost in USD compared with the reference price

    @property
    def value(self) -> float:
        return self.quantity * self.price


@dataclass(frozen=True)
class Rejection:
    """An order the broker did not execute."""

    order: Order
    time: pd.Timestamp
    why: str
