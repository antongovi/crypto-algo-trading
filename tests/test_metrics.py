import numpy as np
import pandas as pd
import pytest

from bot.engine.portfolio import ClosedTrade
from bot.reporting import metrics

T = pd.Timestamp("2024-01-01", tz="UTC")


def curve_of(nav, start="2023-12-31"):
    """Daily bars: the first one opens on `start` and closes a day later."""
    closes = pd.date_range(start, periods=len(nav), freq="1D", tz="UTC") + pd.Timedelta(days=1)
    nav = np.asarray(nav, dtype=float)
    return pd.DataFrame(
        {"equity": nav * 100, "nav": nav, "cash": nav * 50, "contributed": 100.0}, index=closes
    )


def trade(bought, sold, fees=1.0, slippage=0.5):
    return ClosedTrade("BTC", T, T, 1.0, bought, sold, fees, slippage, "in", "out")


def test_known_values():
    result = metrics.summarize(
        curve_of([1.1, 0.88, 1.32]), [trade(100, 111), trade(100, 96)], []
    )
    assert result["total_return"] == pytest.approx(0.32)
    assert result["max_drawdown"] == pytest.approx(-0.2)
    returns = np.array([0.1, -0.2, 0.5])
    assert result["sharpe"] == pytest.approx(
        returns.mean() / returns.std(ddof=1) * np.sqrt(365.25)
    )
    assert result["win_rate"] == 0.5
    assert result["profit_factor"] == pytest.approx(10 / 5)
    assert result["costs_pct_of_gross_profit"] == pytest.approx(3 / 11.5)
    assert result["exposure"] == pytest.approx(0.5)
    assert result["pnl_usd"] == pytest.approx(32)


def test_yearly_returns_split_at_new_year():
    # First bar is 31 December 2023, which closes exactly at midnight.
    by_year = metrics.by_year(metrics.daily_nav(curve_of([1.1, 1.1, 2.2])))
    assert by_year == pytest.approx({"2023": 0.1, "2024": 1.0})


def test_losing_from_the_start_counts_as_drawdown():
    assert metrics.summarize(curve_of([0.9, 0.95]), [], [])["max_drawdown"] == pytest.approx(-0.1)


def test_no_activity_gives_none_not_errors():
    result = metrics.summarize(curve_of([1, 1, 1]), [], [])
    assert result["sharpe"] is None and result["win_rate"] is None and result["calmar"] is None


def test_worst_drawdowns():
    nav = metrics.daily_nav(curve_of([1.0, 0.9, 1.1, 0.55, 0.8]))
    worst, second = metrics.worst_drawdowns(nav)
    assert worst["depth"] == pytest.approx(-0.5) and worst["recovered"] is None
    assert second["depth"] == pytest.approx(-0.1) and second["recovered"] is not None
    assert worst["peak"] < worst["low"]


def test_intraday_bars_group_into_the_day_they_belong_to():
    """Every 4h close of a day counts for that day, including the one at midnight."""
    closes = pd.date_range("2024-01-01 04:00", periods=12, freq="4h", tz="UTC")
    curve = pd.DataFrame({"nav": np.linspace(1.01, 1.12, 12)}, index=closes)
    daily = metrics.daily_nav(curve)
    assert [d.day for d in daily.index] == [31, 1, 2]
    assert daily.tolist() == pytest.approx([1.0, 1.06, 1.12])
