"""Technical indicators. Each value uses only its own bar and earlier ones."""

import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def atr(bars: pd.DataFrame, period: int) -> pd.Series:
    """Average true range (Wilder): the typical size of a bar, gaps included."""
    previous = bars["close"].shift()
    ranges = [
        bars["high"] - bars["low"],
        (bars["high"] - previous).abs(),
        (bars["low"] - previous).abs(),
    ]
    true_range = pd.concat(ranges, axis=1).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int) -> pd.Series:
    """Relative strength index (Wilder): 0 after only losses, 100 after only gains."""
    change = series.diff()
    smooth = {"alpha": 1 / period, "adjust": False, "min_periods": period}
    gains = change.clip(lower=0).ewm(**smooth).mean()
    losses = (-change.clip(upper=0)).ewm(**smooth).mean()
    return 100 * gains / (gains + losses)


def prior_high(bars: pd.DataFrame, period: int) -> pd.Series:
    """Highest high of the previous `period` bars, not counting the current one."""
    return bars["high"].rolling(period).max().shift()


def prior_low(bars: pd.DataFrame, period: int) -> pd.Series:
    return bars["low"].rolling(period).min().shift()
