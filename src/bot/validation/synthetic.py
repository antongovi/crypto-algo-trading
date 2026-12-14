"""Alternative price histories built from pieces of the real one."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bot.data import BAR_LENGTH, DataError
from bot.strategies.base import Market

OHLC = ["open", "high", "low", "close"]
USUAL_VOLUME_DAYS = 90


def synthetic_market(
    market: Market, timeframe: str, start: pd.Timestamp, end: pd.Timestamp, block_bars: int,
    rng: np.random.Generator,
) -> Market:
    """Rebuild prices from randomly drawn blocks of bars from [start, end).

    All coins take the same blocks, so they still move together, and volume stays with its bar. With long blocks, short-term
    behaviour survives and only the sequence of events changes. With `block_bars=1` any pattern
    in time is destroyed, while the size and average of the moves stay the same.

    Bars before `start` are replaced too, as indicators must not be warmed up on real prices.
    `timeframe` must be the strategy's fastest; slower ones are rebuilt from it.
    """
    frames = market[timeframe]
    index = pd.DatetimeIndex(sorted(set().union(*(f.index for f in frames.values()))))
    index = index[index < end]
    # Each bar's prices relative to the previous close.
    relative = np.stack(
        [
            frame[OHLC].div(frame["close"].shift(), axis=0).reindex(index).to_numpy()
            for frame in frames.values()
        ],
        axis=1,
    )
    # Volume relative to what was usual at the time, as its level drifts a lot over the years.
    usual = int(pd.Timedelta(days=USUAL_VOLUME_DAYS) / BAR_LENGTH[timeframe])
    volumes = np.column_stack(
        [
            (frame["volume"] / frame["volume"].rolling(usual, min_periods=1).mean())
            .reindex(index).fillna(1.0).to_numpy()
            for frame in frames.values()
        ]
    )
    pool = np.flatnonzero((index >= start) & np.isfinite(relative).all(axis=(1, 2)))
    if len(pool) == 0:
        raise DataError("no bars to build synthetic prices from")
    blocks = -(-len(index) // block_bars)
    starts = rng.integers(0, len(pool), size=blocks)
    picks = pool[(starts[:, None] + np.arange(block_bars)).ravel()[: len(index)] % len(pool)]
    drawn = relative[picks]

    closes = np.cumprod(drawn[:, :, 3], axis=0)
    previous = np.vstack([np.ones(closes.shape[1]), closes[:-1]])
    prices = 100 * drawn * previous[:, :, None]
    built = {
        coin: pd.DataFrame(prices[:, i], index=index, columns=OHLC).assign(volume=volumes[picks, i])
        for i, coin in enumerate(frames)
    }
    result = {timeframe: built}
    for slower, coins in market.items():
        if slower != timeframe:
            how = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
            result[slower] = {
                coin: built[coin].resample(BAR_LENGTH[slower]).agg(how).dropna() for coin in coins
            }
    return result
