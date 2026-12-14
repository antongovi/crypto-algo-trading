"""Bulk candles from Binance's public archive (data.binance.vision).

The archive has one zip per finished month, plus one per day for recent days. Every file is
verified against its published SHA-256 checksum.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from bot.data import COLUMNS, DataError, empty_bars, make_bars

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision"
WORKERS = 16
# Files switched from milliseconds to microseconds in 2025. Any millisecond timestamp before
# the year 5138 is below this value, and any microsecond one after 1973 is above it.
MICROSECONDS_ABOVE = 100_000_000_000_000


def _session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=5, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=WORKERS))
    return session


def fetch(symbol: str, timeframe: str, start: pd.Timestamp) -> pd.DataFrame:
    """All archived bars opening at or after `start`. `symbol` is like BTCUSDT."""
    with _session() as session:
        months = _list(session, "monthly", symbol, timeframe, start.strftime("%Y-%m"))
        if months:
            days_from = (pd.Period(max(months), freq="M") + 1).strftime("%Y-%m-01")
        else:
            days_from = start.strftime("%Y-%m-%d")
        days = _list(session, "daily", symbol, timeframe, days_from)
        keys = [*months.values(), *days.values()]
        with ThreadPoolExecutor(WORKERS) as pool:
            parts = list(pool.map(lambda key: _download(session, key), keys))
    if not parts:
        return empty_bars()
    bars = pd.concat(parts)
    return bars[bars.index >= start]


def _list(
    session: requests.Session, period: str, symbol: str, timeframe: str, first: str
) -> dict[str, str]:
    """Available files as {date: key}, for dates >= `first`."""
    prefix = f"data/spot/{period}/klines/{symbol}/{timeframe}/"
    found: dict[str, str] = {}
    marker = ""
    while True:
        response = session.get(BUCKET, params={"prefix": prefix, "marker": marker}, timeout=30)
        response.raise_for_status()
        keys = re.findall(r"<Key>([^<]+)</Key>", response.text)
        for key in keys:
            if match := re.search(r"-(\d{4}-\d{2}(?:-\d{2})?)\.zip$", key):
                found[match.group(1)] = key
        if "<IsTruncated>true</IsTruncated>" not in response.text:
            return {day: key for day, key in sorted(found.items()) if day >= first}
        marker = keys[-1]


def _download(session: requests.Session, key: str) -> pd.DataFrame:
    content = session.get(f"{FILES}/{key}", timeout=60)
    content.raise_for_status()
    checksum = session.get(f"{FILES}/{key}.CHECKSUM", timeout=60)
    checksum.raise_for_status()
    if hashlib.sha256(content.content).hexdigest() != checksum.text.split()[0]:
        raise DataError(f"checksum mismatch: {key}")
    return parse_zip(content.content)


def parse_zip(content: bytes) -> pd.DataFrame:
    """Parse one archive zip (a single headerless CSV) into bars."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        with archive.open(archive.namelist()[0]) as file:
            rows = pd.read_csv(file, header=None, usecols=range(6), names=["open_time", *COLUMNS])
    micro = rows["open_time"] > MICROSECONDS_ABOVE
    rows["open_time"] = rows["open_time"].where(~micro, rows["open_time"] // 1000)
    return make_bars(rows)
