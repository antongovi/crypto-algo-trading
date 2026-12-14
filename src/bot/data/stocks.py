"""The S&P 500 as a yardstick: an ETF (SPY) with dividends reinvested. Never traded.

Prices come from Yahoo's public chart data. They only feed comparisons, so a failed download
must never stop the bot.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from bot.data import DataError

URL = "https://query1.finance.yahoo.com/v8/finance/chart/SPY"
FIRST_DAY = pd.Timestamp("2018-12-01", tz="UTC")
FINAL_AFTER = pd.Timedelta(hours=22)  # UTC hour by which a session's closing price is final
OVERLAP = pd.Timedelta(days=7)
STALE_AFTER = pd.Timedelta(days=6)  # longer than any holiday weekend


def update(path: Path, now: pd.Timestamp) -> None:
    """Add finished sessions to the stored prices. Known ones are never changed."""
    stored = load(path)
    latest_possible = (now - FINAL_AFTER).floor("1D")
    if len(stored) and stored.index[-1] >= latest_possible:
        return
    start = stored.index[-1] - OVERLAP if len(stored) else FIRST_DAY
    fetched = _fetch(start, now)
    fetched = fetched[fetched.index <= latest_possible]
    if len(stored):
        fetched = fetched[fetched.index > stored.index[-1]]
    if fetched.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    pd.concat([stored, fetched]).to_csv(temporary, index_label="day")
    temporary.replace(path)


def load(path: Path) -> pd.DataFrame:
    """Columns close and dividend, by session day."""
    if not path.is_file():
        return pd.DataFrame(columns=["close", "dividend"], index=pd.DatetimeIndex([], tz="UTC"))
    prices = pd.read_csv(path, index_col="day")
    prices.index = pd.to_datetime(prices.index, utc=True)
    return prices


def value_at(prices: pd.DataFrame, times: pd.DatetimeIndex) -> pd.Series:
    """Value of one dollar invested on the first day, at each time, dividends reinvested."""
    growth = ((prices["close"] + prices["dividend"]) / prices["close"].shift()).fillna(1.0).cumprod()
    position = (growth.index + FINAL_AFTER).searchsorted(times, side="right") - 1
    if (position < 0).any():
        raise DataError("S&P 500 prices don't go back far enough")
    return pd.Series(growth.to_numpy()[position], index=times)


def is_stale(prices: pd.DataFrame, now: pd.Timestamp) -> bool:
    return prices.empty or now - prices.index[-1] > STALE_AFTER


def _fetch(start: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    query = {
        "period1": int(start.timestamp()), "period2": int(now.timestamp()), "interval": "1d",
        "events": "div",
    }
    try:
        response = requests.get(URL, params=query, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        response.raise_for_status()
        result = response.json()["chart"]["result"][0]
        days = pd.to_datetime(result["timestamp"], unit="s", utc=True).floor("1D")
        close = pd.Series(result["indicators"]["quote"][0]["close"], index=days, dtype=float)
        paid = {
            pd.Timestamp(d["date"], unit="s", tz="UTC").floor("1D"): float(d["amount"])
            for d in result.get("events", {}).get("dividends", {}).values()
        }
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
        raise DataError(f"S&P 500 prices: {type(exc).__name__}") from None
    prices = pd.DataFrame({"close": close}).dropna()
    prices = prices[~prices.index.duplicated()]
    if prices.empty or (prices["close"] <= 0).any():
        raise DataError("S&P 500 prices: empty or corrupt")
    prices["dividend"] = pd.Series(paid, dtype=float).reindex(prices.index).fillna(0.0)
    return prices.rename_axis("day")
