"""Market data: fetchers, parquet cache, quality checks.

Bars are DataFrames with float columns `COLUMNS` and a UTC `open_time` index. A bar's
`open_time` is when it starts; it may only be used for decisions once it has closed, at
`open_time + BAR_LENGTH[timeframe]`.
"""

import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]
BAR_LENGTH = {"1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4), "1d": pd.Timedelta(days=1)}


class DataError(Exception):
    """Market data is missing, corrupt or could not be fetched."""


class Unavailable(DataError):
    """A temporary outage. The next run tries again and catches up, so nothing is lost."""


class Unreachable(Unavailable):
    """The exchange doesn't respond at all."""


def make_bars(rows: pd.DataFrame, unit: str = "ms") -> pd.DataFrame:
    """Build bars from a frame whose `open_time` column holds integer epoch timestamps."""
    index = pd.to_datetime(rows["open_time"], unit=unit, utc=True).astype("datetime64[ms, UTC]")
    bars = rows[COLUMNS].astype("float64")
    bars.index = pd.DatetimeIndex(index, name="open_time")
    return bars


def empty_bars() -> pd.DataFrame:
    return make_bars(pd.DataFrame(columns=["open_time", *COLUMNS]).astype({"open_time": "int64"}))


def only_closed(bars: pd.DataFrame, timeframe: str, now: pd.Timestamp) -> pd.DataFrame:
    """Drop bars that had not finished by `now`."""
    return bars[bars.index + BAR_LENGTH[timeframe] <= now]
