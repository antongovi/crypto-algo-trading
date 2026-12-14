"""Recent candles from any exchange's public API, via ccxt. No API keys involved."""

from __future__ import annotations

import time
from typing import Any

import ccxt
import pandas as pd

from bot.data import BAR_LENGTH, COLUMNS, DataError, Unreachable, empty_bars, make_bars, only_closed

ATTEMPTS = 4


def connect(exchange_id: str) -> ccxt.Exchange:
    """Public, unauthenticated client."""
    return getattr(ccxt, exchange_id)({"enableRateLimit": True, "timeout": 30_000})


def fetch(
    exchange: Any, symbol: str, timeframe: str, start: pd.Timestamp, now: pd.Timestamp
) -> pd.DataFrame:
    """Closed bars opening at or after `start`. `symbol` is like BTC/USDC.

    Exchanges limit how far back they go (Kraken: about 720 bars), so the result can begin
    later than `start`. Callers that need continuity must check the first bar.
    """
    step = int(BAR_LENGTH[timeframe].total_seconds() * 1000)
    since = int(start.timestamp() * 1000)
    end = int(now.timestamp() * 1000)
    rows: list[list] = []
    while since < end:
        page = [row for row in _page(exchange, symbol, timeframe, since) if row[0] >= since]
        if not page:
            break
        rows += page
        since = page[-1][0] + step
    if not rows:
        return empty_bars()
    bars = make_bars(pd.DataFrame(rows, columns=["open_time", *COLUMNS]))
    return only_closed(bars, timeframe, now)


def _page(exchange: Any, symbol: str, timeframe: str, since: int) -> list[list]:
    for attempt in range(ATTEMPTS):
        try:
            return exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
        except ccxt.NetworkError as exc:
            if attempt == ATTEMPTS - 1:
                raise Unreachable(f"{exchange.id} {symbol} {timeframe}: {exc}") from exc
            time.sleep(2**attempt)
        except ccxt.BaseError as exc:
            raise DataError(f"{exchange.id} {symbol} {timeframe}: {exc}") from exc
    raise AssertionError("unreachable")
