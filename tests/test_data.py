import hashlib
import io
import json
import zipfile

import ccxt
import numpy as np
import pandas as pd
import pytest

from bot.config import load_config
from bot.data import DataError, binance_archive, exchange, history, quality

HOUR_MS = 3_600_000


def bars(start="2024-01-01", periods=200, freq="1h") -> pd.DataFrame:
    index = pd.date_range(start, periods=periods, freq=freq, tz="UTC", name="open_time")
    index = index.astype("datetime64[ms, UTC]")
    close = 100 * np.exp(np.random.default_rng(0).normal(0, 0.002, periods).cumsum())
    open_ = np.r_[100.0, close[:-1]]
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * 0.999,
            "close": close,
            "volume": 5.0,
        },
        index=index,
    )


def zipped(rows: list[str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("x.csv", "\n".join(rows))
    return buffer.getvalue()


# --- Binance archive


def test_archive_reads_millisecond_and_microsecond_files():
    """Binance switched units in 2025; misreading one puts bars in the wrong millennium."""
    moment = pd.Timestamp("2025-01-01", tz="UTC")
    ms = int(moment.timestamp() * 1000)
    for stamp in (ms, ms * 1000):
        parsed = binance_archive.parse_zip(zipped([f"{stamp},1,3,0.5,2,10,0,0,0,0,0,0"]))
        assert list(parsed.index) == [moment]
        assert parsed.iloc[0].tolist() == [1, 3, 0.5, 2, 10]


class FakeHttp:
    def __init__(self, files: dict[str, bytes]):
        self.files = files

    def get(self, url, timeout):
        body = self.files[url.removeprefix(binance_archive.FILES + "/")]
        response = type("Response", (), {})()
        response.content, response.text = body, body.decode("latin-1")
        response.raise_for_status = lambda: None
        return response


def test_archive_rejects_bad_checksum():
    content = zipped(["1704067200000,1,3,0.5,2,10"])
    good = hashlib.sha256(content).hexdigest().encode()
    assert len(binance_archive._download(FakeHttp({"k": content, "k.CHECKSUM": good + b"  k"}), "k"))
    with pytest.raises(DataError, match="checksum"):
        binance_archive._download(FakeHttp({"k": content, "k.CHECKSUM": b"bad  k"}), "k")


# --- Exchange API


class FakeExchange:
    """Serves hourly candles up to and including the one still forming, 100 per page."""

    id = "fake"

    def __init__(self, now: pd.Timestamp, count: int, failures: int = 0):
        newest = int(now.floor("1h").timestamp() * 1000)
        self.candles = [[newest - HOUR_MS * i, 1, 2, 0.5, 1, 1] for i in range(count)][::-1]
        self.failures = failures

    def fetch_ohlcv(self, symbol, timeframe, since, limit):
        if self.failures:
            self.failures -= 1
            raise ccxt.NetworkError("down")
        return [candle for candle in self.candles if candle[0] >= since][:100]


NOW = pd.Timestamp("2026-01-10 12:30", tz="UTC")


def test_exchange_pages_and_drops_the_forming_bar():
    result = exchange.fetch(FakeExchange(NOW, 300), "X", "1h", NOW - pd.Timedelta(days=30), NOW)
    assert len(result) == 299
    assert result.index[-1] == pd.Timestamp("2026-01-10 11:00", tz="UTC")
    assert result.index.is_unique


def test_bar_counts_as_closed_exactly_at_its_end():
    now = pd.Timestamp("2026-01-10 12:00", tz="UTC")
    result = exchange.fetch(FakeExchange(now, 5), "X", "1h", now - pd.Timedelta(days=1), now)
    assert result.index[-1] == pd.Timestamp("2026-01-10 11:00", tz="UTC")


def test_exchange_retries_then_fails_loudly(monkeypatch):
    monkeypatch.setattr(exchange.time, "sleep", lambda _: None)
    start = NOW - pd.Timedelta(days=1)
    assert len(exchange.fetch(FakeExchange(NOW, 5, failures=2), "X", "1h", start, NOW)) == 4
    with pytest.raises(DataError, match="down"):
        exchange.fetch(FakeExchange(NOW, 5, failures=99), "X", "1h", start, NOW)


# --- Quality checks


def test_clean_data_passes():
    result = quality.check(bars(), "1h")
    assert result["errors"] == {} and result["gaps"] == [] and result["outliers"] == []
    assert result["coverage_pct"] == 100


def test_gap_is_located():
    result = quality.check(bars().drop(bars().index[50:53]), "1h")
    assert result["gaps"] == [{"from": "2024-01-03T02:00:00+00:00", "missing_bars": 3}]
    assert result["missing_bars"] == 3 and result["errors"] == {}


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("low", 0.0, "non_positive_prices"),
        ("close", np.nan, "missing_values"),
        ("high", 1.0, "impossible_candles"),
        ("volume", -1.0, "negative_volume"),
    ],
)
def test_corrupt_values_are_errors(column, value, error):
    data = bars()
    data.loc[data.index[60], column] = value
    assert error in quality.check(data, "1h")["errors"]


def test_corrupt_timestamps_are_errors():
    data = bars()
    assert "duplicates" in quality.check(pd.concat([data, data[-1:]]), "1h")["errors"]
    assert "unsorted" in quality.check(data[::-1], "1h")["errors"]
    assert "misaligned" in quality.check(data.shift(freq="5min"), "1h")["errors"]
    assert "empty" in quality.check(data[:0], "1h")["errors"]


def test_crash_wick_is_an_outlier_not_an_error():
    data = bars()
    data.loc[data.index[150], "low"] *= 0.5
    result = quality.check(data, "1h")
    assert [o["time"] for o in result["outliers"]] == [data.index[150].isoformat()]
    assert result["errors"] == {}


def test_compare_timeframes():
    hourly = bars(periods=48)
    coarse = hourly.resample("4h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    assert quality.compare_timeframes(hourly, coarse, "4h") == 0
    coarse.iloc[3, coarse.columns.get_loc("close")] *= 1.01
    assert quality.compare_timeframes(hourly, coarse, "4h") == 1
    # The 4h bar that disagrees is skipped once one of its hours is missing.
    assert quality.compare_timeframes(hourly.drop(hourly.index[13]), coarse, "4h") == 0


# --- Cache


@pytest.fixture
def source(root, edit, monkeypatch):
    """One-coin, hourly-only project whose downloads come from `source["data"]`."""
    edit("universe.yaml", "[BTC, ETH, SOL, XRP, ADA, DOGE]", "[BTC]")
    edit("universe.yaml", "[1h, 4h, 1d]", "[1h]")
    state = {"data": bars("2026-01-01", 100), "archive_starts": []}

    def archive(symbol, timeframe, start):
        state["archive_starts"].append(start)
        return state["data"][state["data"].index >= start]

    monkeypatch.setattr(history.binance_archive, "fetch", archive)
    monkeypatch.setattr(history.exchange, "connect", lambda _: object())
    monkeypatch.setattr(history.exchange, "fetch", lambda *_: history.empty_bars())
    return state


def test_second_update_only_downloads_new_bars(root, source):
    config = load_config()
    history.update_history(config, root)
    source["data"] = bars("2026-01-01", 130)
    history.update_history(config, root)
    assert source["archive_starts"][1] == bars("2026-01-01", 100).index[-1] + pd.Timedelta(hours=1)
    pd.testing.assert_frame_equal(
        history.load_history(config, root, "BTC", "1h"), source["data"], check_freq=False
    )


def test_earlier_fetch_start_downloads_everything_again(root, source, edit):
    history.update_history(load_config(), root)
    edit("universe.yaml", "2020-06-01", "2019-06-01")
    history.update_history(load_config(), root)
    assert source["archive_starts"][1] == pd.Timestamp("2019-06-01", tz="UTC")


def test_exact_duplicates_are_dropped_and_counted(root, source):
    clean = source["data"]
    source["data"] = pd.concat([clean, clean[50:51]]).sort_index()
    result = history.update_history(load_config(), root)
    assert result["series"]["BTC 1h"]["duplicates_removed"] == 1
    assert len(history.load_history(load_config(), root, "BTC", "1h")) == len(clean)


def test_conflicting_duplicates_fail(root, source):
    clean = source["data"]
    source["data"] = pd.concat([clean, clean[50:51] * 1.01]).sort_index()
    with pytest.raises(DataError, match="duplicates"):
        history.update_history(load_config(), root)
    report = json.loads((root / history.REPORT).read_text())
    assert report["series"]["BTC 1h"]["errors"]


def test_missing_cache_says_what_to_run(root):
    with pytest.raises(DataError, match="fetch-data"):
        history.load_history(load_config(), root, "BTC", "1h")
