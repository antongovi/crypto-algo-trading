"""Live bars, kept in state/bars so that every decision can be replayed later.

A bar is stored the first time it is seen and never changed, even if the exchange revises it:
the stored value is what the decision was based on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from bot.data import BAR_LENGTH, DataError, Unavailable, empty_bars, exchange, quality

HISTORY_BARS = 720  # as much as Kraken serves
OVERLAP = 3
PATIENCE = pd.Timedelta(hours=2)


@dataclass(frozen=True)
class Update:
    ready: bool  # the newest bar is in
    notes: list[str]


class BarStore:
    def __init__(self, folder: Path, client: Any, quote: str) -> None:
        self.folder = folder
        self.client = client
        self.quote = quote
        self._loaded: dict[Path, pd.DataFrame] = {}

    def load(self, coin: str, timeframe: str) -> pd.DataFrame:
        path = self._path(coin, timeframe)
        if path in self._loaded:
            return self._loaded[path]
        if not path.is_file():
            return empty_bars()
        bars = pd.read_csv(path, index_col="open_time")
        bars.index = pd.to_datetime(bars.index, utc=True).astype("datetime64[ms, UTC]")
        self._loaded[path] = bars.astype("float64")
        return self._loaded[path]

    def update(self, coin: str, timeframe: str, now: pd.Timestamp) -> Update:
        """Add newly closed bars. Raises `DataError` if history was lost or data is corrupt."""
        step = BAR_LENGTH[timeframe]
        expected = now.floor(step) - step
        stored = self.load(coin, timeframe)
        if len(stored) and stored.index[-1] >= expected:
            return Update(True, [])

        name = f"{coin} {timeframe}"
        start = stored.index[-1] - OVERLAP * step if len(stored) else now - HISTORY_BARS * step
        fetched = exchange.fetch(self.client, f"{coin}/{self.quote}", timeframe, start, now)
        if len(stored):
            # Seeing a known bar again proves that nothing between it and the new ones was cut
            # off by the exchange's limit on history.
            if stored.index[-1] not in fetched.index:
                raise DataError(f"{name}: bars after {stored.index[-1]} are no longer available")
            fetched = fetched[fetched.index > stored.index[-1]]
        elif fetched.empty:
            raise DataError(f"{name}: the exchange returned no data")
        bars = pd.concat([stored, fetched]) if len(stored) else fetched
        result = quality.check(bars.iloc[-HISTORY_BARS:], timeframe)
        if result["errors"]:
            raise DataError(f"{name}: corrupt data {result['errors']}")
        new = {bar.isoformat() for bar in fetched.index}
        notes = [
            f"{name}: the exchange has no data for {gap['missing_bars']} bar(s) from {gap['from']}"
            for gap in result["gaps"]
            if len(stored) and _after(gap, step).isoformat() in new
        ]
        self._save(coin, timeframe, bars)
        if bars.index[-1] >= expected:
            return Update(True, notes)
        if now - (expected + step) > PATIENCE:
            raise Unavailable(f"{name}: newest bar is {bars.index[-1]}, expected {expected}")
        return Update(False, notes)  # just closed and not published yet; try again next run

    def _path(self, coin: str, timeframe: str) -> Path:
        return self.folder / f"{coin}_{timeframe}.csv"

    def _save(self, coin: str, timeframe: str, bars: pd.DataFrame) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self._path(coin, timeframe)
        temporary = path.with_suffix(".tmp")
        bars.to_csv(temporary)
        temporary.replace(path)
        self._loaded.pop(path, None)  # read back what was really stored


def _after(gap: dict[str, Any], step: pd.Timedelta) -> pd.Timestamp:
    """The first bar after a gap."""
    return pd.Timestamp(gap["from"]) + gap["missing_bars"] * step
