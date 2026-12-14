"""What the same money would be worth in an S&P 500 ETF."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bot.data import DataError, stocks
from bot.runtime.account import PaperAccount

PRICES = Path("state") / "bars" / "SPY.csv"


class StockIndex:
    """Looks like an account to messages and charts: it has a name, a start and a curve.

    Deposits are invested on the same days as in `like`. Trading costs are ignored.
    """

    name = "sp500"

    def __init__(self, root: Path, like: PaperAccount) -> None:
        prices = stocks.load(root / PRICES)
        own = like.curve
        self.started = like.started
        start = pd.Timestamp(like.started)
        times = pd.DatetimeIndex([start, *own.index])
        value = stocks.value_at(prices, times)
        nav = (value / value.iloc[0]).iloc[1:]
        first = like.config.account.initial_cash_usd
        # A deposit arrives at a bar's open, so it is invested at the previous value.
        before = nav.shift().fillna(1.0)
        units = first + (own["contributed"].diff().fillna(own["contributed"].iloc[0] - first) / before).cumsum()
        self.curve = pd.DataFrame(
            {"equity": units * nav, "nav": nav, "cash": 0.0, "contributed": own["contributed"]}
        )


def stock_index(root: Path, like: PaperAccount | None) -> StockIndex | None:
    """None when there is nothing to compare yet, or no prices."""
    if like is None or like.started is None:
        return None
    try:
        return StockIndex(root, like)
    except DataError:
        return None
