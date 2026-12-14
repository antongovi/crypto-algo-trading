"""Market regimes, judged from BTC's daily closes."""

import pandas as pd

BULL, CHOPPY, BEAR = "bull", "choppy", "bear"
REGIMES = (BULL, CHOPPY, BEAR)
AVERAGE_DAYS = 200
SLOPE_DAYS = 20


def classify(btc_close: pd.Series) -> pd.Series:
    """The regime to assume on each day, using only closes before that day.

    Bull: price above its 200-day average and the average rising. Bear: the opposite on both.
    Choppy: the two disagree. NaN until there is enough history.
    """
    average = btc_close.rolling(AVERAGE_DAYS).mean()
    earlier = average.shift(SLOPE_DAYS)
    regime = pd.Series(CHOPPY, index=btc_close.index, dtype=object)
    regime[(btc_close > average) & (average > earlier)] = BULL
    regime[(btc_close < average) & (average < earlier)] = BEAR
    return regime.where(earlier.notna()).shift()
