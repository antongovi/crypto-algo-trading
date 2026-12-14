import shutil
from pathlib import Path

import pandas as pd
import pytest

from bot.data import stocks

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def fake_stocks(monkeypatch):
    """Weekday prices rising 0.1% a session, instead of a download."""

    def fetch(start, now):
        days = pd.bdate_range(stocks.FIRST_DAY, now.floor("1D"), tz="UTC")
        prices = pd.DataFrame({"close": [100 * 1.001**i for i in range(len(days))]}, index=days)
        prices["dividend"] = 0.0
        return prices[prices.index >= start.floor("1D")].rename_axis("day")

    monkeypatch.setattr(stocks, "_fetch", fetch)


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    """A throwaway project root holding a copy of the real config, safe to modify."""
    shutil.copytree(REPO / "config", tmp_path / "config")
    monkeypatch.setenv("BOT_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture
def edit(root):
    """Replace text in a config file, failing if the text isn't there."""

    def _edit(file: str, old: str, new: str) -> None:
        path = root / "config" / file
        text = path.read_text()
        assert old in text, f"{old!r} not in {file}"
        path.write_text(text.replace(old, new))

    return _edit
