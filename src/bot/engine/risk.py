"""Limits that sit between a strategy and the broker.

Two kinds of stop, both of which block new buying but always allow selling:
- a *halt* stays until it is reset by hand (drawdown breaker, or a breached order limit, which
  means the strategy misbehaved);
- a *daily-loss pause* ends at the next UTC day.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from bot.config import Mode, Risk
from bot.engine.orders import Order, Side

TOLERANCE = 1e-9


@dataclass(frozen=True)
class PortfolioLimits:
    max_positions: int
    max_exposure: float


class RiskManager:
    def __init__(
        self, risk: Risk, limits: PortfolioLimits, coins: tuple[str, ...], mode: Mode
    ) -> None:
        self.risk = risk
        self.limits = limits
        self.coins = frozenset(coins)
        self.mode = mode
        self.halted: str | None = None
        self.peak_nav = 1.0
        self.last_nav = 1.0
        self.day: str | None = None
        self.day_start_nav = 1.0
        self.day_paused = False
        self.order_times: list[pd.Timestamp] = []

    def on_close(self, bar_open: pd.Timestamp, nav: float) -> list[str]:
        """Update drawdown and daily loss after a bar. Returns alerts for anything tripped.

        Uses nav rather than dollars so that a deposit can't hide a loss.
        """
        alerts = []
        day = bar_open.date().isoformat()
        if day != self.day:
            self.day, self.day_start_nav, self.day_paused = day, self.last_nav, False
        self.last_nav = nav
        self.peak_nav = max(self.peak_nav, nav)

        drawdown = 1 - nav / self.peak_nav
        if not self.halted and drawdown >= self.risk.max_drawdown_halt:
            alerts.append(self._halt(f"drawdown of {drawdown:.1%} from the peak"))
        loss = 1 - nav / self.day_start_nav
        if not self.day_paused and loss >= self.risk.hard_limits.max_daily_loss_strategy:
            self.day_paused = True
            alerts.append(f"buying paused until tomorrow: lost {loss:.1%} today")
        return alerts

    def reset(self) -> None:
        """Clear a halt by hand and measure drawdown afresh from here."""
        self.halted = None
        self.peak_nav = self.last_nav

    def buying_blocked(self) -> str | None:
        if not self.risk.trading_enabled:
            return "kill switch is on"
        if self.halted:
            return f"halted: {self.halted}"
        if self.day_paused:
            return "daily loss limit reached"
        return None

    def check(self, order: Order, equity: float) -> str | None:
        """Hard limits on a single order. A breach halts and returns the alert."""
        hour_ago = order.decided_at - pd.Timedelta(hours=1)
        self.order_times = [t for t in self.order_times if t > hour_ago]
        if order.side is Side.BUY:
            breach = self._breach(order, equity)
            if breach:
                return self._halt(breach)
        self.order_times.append(order.decided_at)
        return None

    def _breach(self, order: Order, equity: float) -> str | None:
        hard = self.risk.hard_limits
        if order.coin not in self.coins:
            return f"{order.coin} is not on the allowed list"
        if order.spend > hard.max_order_pct_equity * equity * (1 + TOLERANCE):
            return f"order for {order.spend / equity:.0%} of equity is above the limit"
        if self.mode is not Mode.PAPER and order.spend > hard.max_order_notional_usd:
            return f"order for ${order.spend:.2f} is above the limit"
        if len(self.order_times) >= hard.max_orders_per_hour:
            return f"more than {hard.max_orders_per_hour} orders in an hour"
        return None

    def _halt(self, why: str) -> str:
        self.halted = why
        return f"trading halted until reset: {why}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "halted": self.halted,
            "peak_nav": self.peak_nav,
            "last_nav": self.last_nav,
            "day": self.day,
            "day_start_nav": self.day_start_nav,
            "day_paused": self.day_paused,
            "order_times": [t.isoformat() for t in self.order_times],
        }

    def restore(self, raw: dict[str, Any]) -> None:
        for name, value in raw.items():
            setattr(self, name, value)
        self.order_times = [pd.Timestamp(t) for t in raw["order_times"]]
