"""The local price history: download, cache as parquet, check.

The Binance archive supplies everything up to about yesterday; the exchange API adds the most
recent bars. Later runs only download what is new.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from bot.config import Config
from bot.data import BAR_LENGTH, DataError, binance_archive, empty_bars, exchange, quality

REPORT = Path("reports") / "data_quality.json"


def cache_path(root: Path, source: str, coin: str, quote: str, timeframe: str) -> Path:
    return root / "data" / source / f"{coin}{quote}_{timeframe}.parquet"


def load_history(config: Config, root: Path, coin: str, timeframe: str) -> pd.DataFrame:
    """Cached bars for one coin. Raises if they haven't been downloaded."""
    source = config.universe.history
    path = cache_path(root, source.source, coin, source.quote, timeframe)
    if not path.is_file():
        raise DataError(f"no cached data for {coin} {timeframe}; run `python -m bot fetch-data`")
    return pd.read_parquet(path)


def update_history(
    config: Config, root: Path, refresh: bool = False, offline: bool = False
) -> dict[str, Any]:
    """Bring every cached series up to date and check it. Returns a compact summary.

    The full findings go to reports/data_quality.json. Raises `DataError` on corrupt data.
    """
    universe = config.universe
    if universe.history.source != "binance":
        raise DataError("history can only be downloaded from binance")
    now = pd.Timestamp.now(tz="UTC")
    client = None if offline else exchange.connect(universe.history.source)

    details: dict[str, dict[str, Any]] = {}
    for coin in universe.coins:
        series = {}
        for timeframe in universe.timeframes:
            if client is not None:
                _update(config, root, client, coin, timeframe, now, refresh)
            series[timeframe] = load_history(config, root, coin, timeframe)
            details[f"{coin} {timeframe}"] = {
                **quality.check(series[timeframe], timeframe),
                "duplicates_removed": series[timeframe].attrs["duplicates_removed"],
            }
        for timeframe in set(series) - {"1h"}:
            # Corrupt series fail below; comparing them would only obscure the reason.
            usable = not any(details[f"{coin} {t}"]["errors"] for t in ("1h", timeframe) if t in series)
            if "1h" in series and usable:
                details[f"{coin} {timeframe}"]["disagrees_with_1h"] = quality.compare_timeframes(
                    series["1h"], series[timeframe], timeframe
                )

    report = root / REPORT
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps({"checked_at": now.isoformat(), "series": details}, indent=1))

    if corrupt := {name: d["errors"] for name, d in details.items() if d["errors"]}:
        raise DataError(f"corrupt data: {corrupt} (details in {REPORT})")
    return {
        "report": str(REPORT),
        "series": {
            name: {
                "first": d["first"][:10],
                "last": d["last"][:16],
                "bars": d["bars"],
                "coverage_pct": d["coverage_pct"],
                "missing_bars": d["missing_bars"],
                "zero_volume": d["zero_volume"],
                "outliers": len(d["outliers"]),
                "duplicates_removed": d["duplicates_removed"],
                "disagrees_with_1h": d.get("disagrees_with_1h"),
            }
            for name, d in details.items()
        },
    }


def _update(
    config: Config, root: Path, client: Any, coin: str, timeframe: str,
    now: pd.Timestamp, refresh: bool,
) -> None:
    source = config.universe.history
    path = cache_path(root, source.source, coin, source.quote, timeframe)
    wanted = pd.Timestamp(source.fetch_start, tz="UTC")

    cached, removed = empty_bars(), 0
    if path.is_file() and not refresh:
        existing = pd.read_parquet(path)
        # Start over if the config now asks for an earlier start than the cache was built with.
        if pd.Timestamp(existing.attrs["fetch_start"]) <= wanted:
            cached, removed = existing, existing.attrs["duplicates_removed"]

    step = BAR_LENGTH[timeframe]
    start = cached.index[-1] + step if len(cached) else wanted
    parts = [cached]
    if now - start > pd.Timedelta(days=2):
        parts.append(binance_archive.fetch(f"{coin}{source.quote}", timeframe, start))
        if len(parts[-1]):
            start = parts[-1].index[-1] + step
    parts.append(exchange.fetch(client, f"{coin}/{source.quote}", timeframe, start, now))

    bars = pd.concat([part for part in parts if len(part)] or [cached])
    # The archive holds a few rows twice. Exact copies are harmless and dropped; two different
    # bars for the same time are left in, so that the quality check fails.
    copies = bars.reset_index().duplicated().to_numpy()
    bars = bars[~copies]
    bars.attrs = {
        "fetch_start": wanted.isoformat(),
        "duplicates_removed": removed + int(copies.sum()),
    }
    # Written to a temporary file first, so an interrupted run can't leave a broken cache.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    bars.to_parquet(temporary)
    temporary.replace(path)


def load_early(
    config: Config, root: Path, coin: str, timeframe: str, start: date, end: date
) -> pd.DataFrame:
    """Bars from before the main history, downloaded on first use and cached separately."""
    quote = config.universe.history.quote
    path = cache_path(root, "binance_early", coin, quote, timeframe)
    if not path.is_file():
        bars = binance_archive.fetch(f"{coin}{quote}", timeframe, pd.Timestamp(start, tz="UTC"))
        bars = bars[bars.index < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)]
        bars = bars[~bars.reset_index().duplicated().to_numpy()]
        if errors := quality.check(bars, timeframe)["errors"]:
            raise DataError(f"corrupt early data for {coin} {timeframe}: {errors}")
        path.parent.mkdir(parents=True, exist_ok=True)
        bars.to_parquet(path)
    return pd.read_parquet(path)
