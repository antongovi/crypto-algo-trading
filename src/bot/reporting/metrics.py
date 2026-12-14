"""Performance statistics from an equity curve and a list of closed trades.

Ratios are fractions (0.1 = 10%). Anything undefined, such as a win rate without trades, is None.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from bot.engine.portfolio import ClosedTrade

DAYS_PER_YEAR = 365.25  # crypto trades every day


def daily_nav(curve: pd.DataFrame) -> pd.Series:
    """Value per unit at the end of each UTC day, with the starting value of 1 in front.

    Curve times are bar closes, so a close at exactly midnight belongs to the day just ended.
    """
    day = (curve.index - pd.Timedelta(milliseconds=1)).floor("1D")
    daily = curve["nav"].groupby(day).last().asfreq("1D").ffill()
    start = pd.Series([1.0], index=[daily.index[0] - pd.Timedelta(days=1)])
    return pd.concat([start, daily])


def drawdown(nav: pd.Series) -> pd.Series:
    """Fraction below the highest value so far (0 at a peak, -0.3 when 30% below)."""
    return nav / nav.cummax().clip(lower=1.0) - 1


def sharpe(returns: pd.Series) -> float | None:
    """Annualised mean / volatility of daily returns, with no risk-free rate subtracted."""
    deviation = returns.std()
    if len(returns) < 2 or not deviation > 1e-12:
        return None
    return float(returns.mean() / deviation * math.sqrt(DAYS_PER_YEAR))


def sortino(returns: pd.Series) -> float | None:
    """Like Sharpe, but only downside moves count as risk."""
    downside = math.sqrt((returns.clip(upper=0) ** 2).mean())
    if len(returns) < 2 or downside < 1e-12:
        return None
    return float(returns.mean() / downside * math.sqrt(DAYS_PER_YEAR))


def summarize(curve: pd.DataFrame, trades: list[ClosedTrade], fills: list) -> dict[str, Any]:
    """Headline metrics for one run."""
    nav = daily_nav(curve)
    returns = nav.pct_change().dropna()
    years = len(returns) / DAYS_PER_YEAR
    growth = float(curve["nav"].iloc[-1])
    cagr = growth ** (1 / years) - 1 if growth > 0 else -1.0
    # From every bar rather than daily values, so that intraday lows count.
    worst = float(drawdown(curve["nav"]).min())

    wins = [t.pnl for t in trades if t.pnl > 0]
    losses = [t.pnl for t in trades if t.pnl <= 0]
    gross_profit = sum(max(t.pnl_before_costs, 0) for t in trades)
    trade_costs = sum(t.fees + t.slippage for t in trades)
    exposure = 1 - curve["cash"] / curve["equity"]
    return {
        "start": curve.index[0].isoformat(),
        "end": curve.index[-1].isoformat(),
        "total_return": growth - 1,
        "cagr": cagr,
        "sharpe": sharpe(returns),
        "sortino": sortino(returns),
        "max_drawdown": worst,
        "calmar": cagr / -worst if worst < 0 else None,
        "pnl_usd": float(curve["equity"].iloc[-1] - curve["contributed"].iloc[-1]),
        "contributed_usd": float(curve["contributed"].iloc[-1]),
        "final_equity_usd": float(curve["equity"].iloc[-1]),
        "trades": len(trades),
        "trades_per_week": len(trades) / (years * DAYS_PER_YEAR / 7),
        "win_rate": len(wins) / len(trades) if trades else None,
        "average_win_usd": float(np.mean(wins)) if wins else None,
        "average_loss_usd": float(np.mean(losses)) if losses else None,
        "profit_factor": sum(wins) / -sum(losses) if sum(losses) < 0 else None,
        "exposure": float(exposure.mean()),
        # Paid on every fill, including positions still open.
        "fees_usd": sum(f.fee for f in fills),
        "slippage_usd": sum(f.slippage for f in fills),
        # Closed trades only: costs against what winners made before costs.
        "costs_pct_of_gross_profit": trade_costs / gross_profit if gross_profit > 0 else None,
        "return_by_year": by_year(nav),
    }


def by_year(nav: pd.Series) -> dict[str, float]:
    """Return within each calendar year, from daily values."""
    year_end = nav.groupby(nav.index.year).last()
    # The first entry is the starting value, dated the day before trading began.
    starts = year_end.shift()
    starts.iloc[0] = nav.iloc[0]
    yearly = year_end / starts - 1
    first_traded = nav.index[1].year
    return {str(year): float(value) for year, value in yearly.items() if year >= first_traded}


def worst_drawdowns(nav: pd.Series, count: int = 5) -> list[dict[str, Any]]:
    """The deepest separate drawdowns: peak, low, and recovery (None if still under water)."""
    under = drawdown(nav)
    in_drawdown = under < 0
    episode = (in_drawdown != in_drawdown.shift(fill_value=False)).cumsum()[in_drawdown]
    found = []
    for _, part in under[in_drawdown].groupby(episode):
        before = nav.index.get_loc(part.index[0]) - 1
        after = nav.index.get_loc(part.index[-1]) + 1
        found.append(
            {
                "depth": float(part.min()),
                "peak": nav.index[max(before, 0)],
                "low": part.idxmin(),
                "recovered": nav.index[after] if after < len(nav) else None,
            }
        )
    return sorted(found, key=lambda d: d["depth"])[:count]
