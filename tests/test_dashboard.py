"""The dashboard, built from the state left behind by the fake-exchange bot."""

import json
import re
import shutil

import pandas as pd
import pytest

from bot.config import load_config
from bot.reporting.dashboard import build_dashboard
from conftest import REPO
from test_runtime import DAY, HOUR, START, Bot


@pytest.fixture
def bot(root, monkeypatch):
    monkeypatch.setattr("bot.data.exchange.time.sleep", lambda seconds: None)
    (root / "reports").mkdir()
    for name in ("ensemble_1d_v1", "rotation_1d_v2"):
        shutil.copy(REPO / "reports" / f"{name}.json", root / "reports")
        (root / "reports" / f"{name}.html").write_text("report")
    return Bot(root)


def build(bot, now=None):
    result = build_dashboard(load_config(bot.root), bot.root, now or bot.exchange.now)
    html = (bot.root / "site" / "index.html").read_text()
    figures = re.findall(r'<script type="application/json">(.*?)</script>', html, re.S)
    return result, html.split("<script>")[0], [json.loads(f.replace("<\\/", "</")) for f in figures]


def test_first_day(bot):
    bot.run()
    result, html, figures = build(bot)
    assert result["strategies"] == ["ensemble_1d", "rotation_1d"]
    assert "After 1 day, $200.00" in html and "Bot running" in html
    assert "No orders yet" in html
    assert "an S&amp;P 500 fund would have" in html and "Against S&amp;P 500" in html
    assert len(figures) == 2 + 2 + 6  # growth and drawdown, two ranges, six coins


def test_numbers_match_the_accounts(bot):
    for day in range(60):
        bot.run(START + day * DAY)
    _, html, figures = build(bot)
    for name, label in (("ensemble_1d", "Ensemble"), ("rotation_1d", "Rotation")):
        state = bot.state(name)
        equity = state["history"]["curve"][-1][1]
        assert f"<td>{label}</td><td>${equity:.2f}</td>" in html
        line = next(t for t in figures[0]["data"] if t["line"]["color"] == f"${name}")
        assert line["y"][0] == 100 and line["y"][-1] == pytest.approx(equity)
    fills = sum(len(bot.state(n)["history"]["fills"]) for n in ("ensemble_1d", "rotation_1d"))
    assert fills > 0 and len(re.findall(r"<td>(?:Bought|Sold) ", html)) == fills
    # Chart times are local: midnight UTC is one o'clock in Madrid in winter.
    assert figures[0]["data"][0]["x"][0].endswith("T01:00")
    assert (bot.root / "site" / "reports" / "ensemble_1d_v1.html").is_file()


def test_problems_are_visible(bot, edit):
    bot.run()
    bot.exchange.down = True
    bot.run(START + DAY + HOUR)
    assert "Last run had a problem" in build(bot)[1]

    edit("risk.yaml", "trading_enabled: true", "trading_enabled: false")
    assert "Kill switch on" in build(bot)[1]

    edit("costs.yaml", "slippage: 0.0005", "slippage: 0.0001")
    result, html, _ = build(bot)
    assert result["unreadable"] and "give it a new version" in html


def test_building_never_changes_the_state(bot):
    for day in range(3):
        bot.run(START + day * DAY)
    folder = bot.root / "state"
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    build(bot, pd.Timestamp("2025-12-05", tz="UTC"))
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before
