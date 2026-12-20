"""The hourly paper runner, against a fake exchange with a clock we control."""

import json

import ccxt
import pandas as pd
import pytest
import requests

from bot.config import load_config
from bot.data import BAR_LENGTH, DataError, Unavailable, stocks
from bot.runtime import runner as runner_module
from bot.runtime.account import PaperAccount, real_cost, same
from bot.runtime.benchmark import stock_index
from bot.runtime.feed import BarStore
from bot.runtime.gate import evaluate
from bot.runtime.runner import Runner
from bot.runtime.telegram import Telegram, TelegramError
from helpers import make_market

COINS = ("BTC", "ETH", "SOL", "XRP", "ADA", "DOGE")
DAY, HOUR = pd.Timedelta(days=1), pd.Timedelta(hours=1)
START = pd.Timestamp("2025-12-01 00:07", tz="UTC")  # a Monday


class FakeExchange:
    """Serves the latest 720 bars as of `now`, the current unfinished one included."""

    id = "fake"

    def __init__(self, seed=0):
        self.now = START
        self.market = make_market(950, COINS, "1d", seed, 0.04)
        four_hourly = make_market(5000, COINS, "4h", seed + 1, 0.015)["4h"]
        self.market["4h"] = {
            coin: bars.set_axis(
                pd.date_range(end="2026-07-01", periods=5000, freq="4h", tz="UTC", unit="ms"),
            ).rename_axis("open_time")
            for coin, bars in four_hourly.items()
        }
        self.down = False
        self.hidden = set()  # (coin, timeframe, bar) that the exchange doesn't have

    def bars(self, symbol, timeframe):
        coin = symbol.split("/")[0]
        bars = self.market[timeframe][coin]
        bars = bars[bars.index <= self.now]
        return bars[[(coin, timeframe, time) not in self.hidden for time in bars.index]]

    def fetch_ohlcv(self, symbol, timeframe, since, limit):
        if self.down:
            raise ccxt.NetworkError("exchange is down")
        bars = self.bars(symbol, timeframe).iloc[-720:]
        bars = bars[bars.index >= pd.Timestamp(since, unit="ms", tz="UTC")]
        return [[int(t.timestamp() * 1000), *row] for t, row in zip(bars.index, bars.to_numpy())]

    def fetch_ticker(self, symbol):
        last = float(self.bars(symbol, "4h")["close"].iloc[-1])
        return {"ask": last * 1.001, "bid": last * 0.999}


class FakeTelegram:
    configured = True

    def __init__(self):
        self.sent, self.broken = [], False

    def send(self, text, rich=False, link=None):
        if self.broken:
            raise TelegramError("could not reach Telegram")
        self.sent.append(text)


class Bot:
    """A fresh process for every run, as in production."""

    def __init__(self, root):
        self.root, self.exchange, self.telegram = root, FakeExchange(), FakeTelegram()

    def run(self, at=None, **options):
        if at is not None:
            self.exchange.now = at
        runner = Runner(load_config(self.root), self.root, self.exchange, self.telegram)
        return runner.run(self.exchange.now, **options)

    def state(self, name):
        return json.loads((self.root / "state" / f"{name}.json").read_text())

    def account(self, name):
        return PaperAccount(load_config(self.root), self.root / "state", name)

    def said(self, text):
        return [message for message in self.telegram.sent if text in message]


@pytest.fixture
def bot(root, edit, monkeypatch):
    edit(
        "paper.yaml",
        "[ensemble_1d, rotation_1d]",
        "[tsmom_1d, trend_4h]",
    )
    monkeypatch.setattr("bot.data.exchange.time.sleep", lambda seconds: None)
    return Bot(root)


def hours(count, start=START):
    return [start + i * HOUR for i in range(count)]


# --- Runner


def test_first_run_starts_from_the_latest_bar_only(bot):
    result = bot.run()
    assert not result["errors"]
    assert set(result["bars_processed"].values()) == {1}
    assert len(bot.said("Paper trading has started")) == 1


def test_repeating_a_run_changes_nothing(bot):
    for at in (START, START + DAY):
        bot.run(at)
    before = {n: bot.state(n) for n in ("tsmom_1d", "trend_4h", "btc_hold")}
    sent = len(bot.telegram.sent)
    result = bot.run(START + DAY + pd.Timedelta(minutes=20))
    assert set(result["bars_processed"].values()) == {0}
    assert {n: bot.state(n) for n in before} == before
    assert len(bot.telegram.sent) == sent


def test_missed_runs_are_caught_up_with_the_same_outcome(root, bot, tmp_path_factory):
    import shutil

    other_root = tmp_path_factory.mktemp("other")
    shutil.copytree(root / "config", other_root / "config")
    irregular = Bot(other_root)
    for step in range(0, 30 * 24, 4):
        assert not bot.run(START + step * HOUR)["errors"]
    for step in (0, 5, 100, 101, 400, 30 * 24 - 4):
        assert not irregular.run(START + step * HOUR)["errors"]

    traded = 0
    for name in ("tsmom_1d", "trend_4h", "btc_hold", "equal_weight"):
        ours, theirs = bot.state(name), irregular.state(name)
        assert same(ours["engine"], theirs["engine"])
        assert same(ours["history"]["curve"], theirs["history"]["curve"])
        assert len(ours["history"]["fills"]) == len(theirs["history"]["fills"])
        traded += len(ours["history"]["fills"])
        assert bot.account(name).missing_bars() == 0
    assert traded > 10


def test_every_fill_is_announced_once(bot):
    for step in range(0, 20 * 24, 4):
        bot.run(START + step * HOUR)
    fills = [f for n in ("tsmom_1d", "trend_4h") for f in bot.state(n)["history"]["fills"]]
    assert fills
    assert len(bot.said("Bought")) == sum(f["side"] == "buy" for f in fills)
    assert len(bot.said("Sold")) == sum(f["side"] == "sell" for f in fills)
    # Orders sent on time have the market price of that moment on record.
    assert all(f["seen_price"] for f in fills)


def test_a_broken_strategy_does_not_stop_the_others(bot, monkeypatch):
    bot.run()
    real = PaperAccount.advance

    def advance(self, market):
        journal = real(self, market)
        if self.name == "tsmom_1d":
            raise RuntimeError("bug")
        return journal

    with monkeypatch.context() as patch:
        patch.setattr(PaperAccount, "advance", advance)
        result = bot.run(START + DAY)
    assert result["errors"] == ["tsmom_1d: bug"]
    assert result["bars_processed"]["trend_4h"] == 6
    assert len(bot.state("tsmom_1d")["history"]["curve"]) == 1  # nothing half-done was saved
    days = next(c for c in bot.state("runner")["gates"]["tsmom_1d"]["checks"] if "Days" in c["name"])
    assert days["detail"] == "1/90 days"
    assert bot.said("tsmom_1d: bug")
    assert len(bot.state("runner")["failures"]) == 1

    assert bot.run(START + DAY + HOUR)["bars_processed"]["tsmom_1d"] == 1


def test_outage_is_reported_then_caught_up(bot):
    bot.run()
    bot.exchange.down = True
    for at in hours(13, START + DAY):
        assert len(bot.run(at)["errors"]) == 1  # not one per coin
    assert len(bot.said("had a problem")) == 3  # at once, then every six hours
    bot.exchange.down = False
    result = bot.run(START + DAY + 13 * HOUR)
    assert not result["errors"]
    assert result["bars_processed"]["tsmom_1d"] == 1 and result["bars_processed"]["trend_4h"] == 9
    assert bot.said("started the bot 37 hours late")
    # A temporary outage that was caught up is explained, so it doesn't count against the gate.
    assert bot.state("runner")["failures"] == []


def test_unsent_messages_are_kept_for_the_next_run(bot):
    bot.telegram.broken = True
    assert "could not reach Telegram" in bot.run()["errors"][0]
    bot.telegram.broken = False
    bot.run(START + pd.Timedelta(minutes=30))
    assert len(bot.said("Paper trading has started")) == 1


def test_summaries_come_once_every_morning_and_cover_the_week_on_monday(bot):
    sent = []
    for at in hours(24 * 9):
        bot.telegram.sent.clear()
        bot.run(at)
        local = at.tz_convert("Europe/Madrid")
        sent += [(local.day, local.hour, "day") for _ in bot.said("Good morning")]
        sent += [(local.day, local.hour, "week") for _ in bot.said("Your week")]
    days = [(day, 8, "day") for day in range(2, 10)]
    days[6] = (8, 8, "week")
    assert sent == days


def test_summary_comes_late_rather_than_never(bot):
    bot.run()
    bot.run(START + DAY + 13 * HOUR)
    (text,) = bot.said("Good morning")
    assert "Momentum" in text and "Hold BTC" in text
    # Telegram reads this as HTML, where a bare & is an error.
    assert "S&amp;P 500" in text and "S&P" not in text


def test_summary_numbers(passing):
    from bot.runtime.messages import summary

    _, ours, btc = passing
    ours.history["curve"] = [
        ["2026-03-01T00:00:00+00:00", 100.0, 1.0, 0.0, 100.0],
        ["2026-03-02T00:00:00+00:00", 110.0, 1.1, 0.0, 100.0],
        # A $100 deposit and a $4 loss.
        ["2026-03-03T00:00:00+00:00", 206.0, 1.08, 0.0, 200.0],
    ]
    btc.history["curve"] = [["2026-03-03T00:00:00+00:00", 101.0, 1.01, 0.0, 100.0]]
    fill = ours.history["fills"][0]
    ours.history["fills"] = [fill | {"time": f"2026-03-0{d}T00:00:00+00:00"} for d in (2, 3)]
    now = pd.Timestamp("2026-03-03 08:07", tz="Europe/Madrid")
    text = summary([ours], [btc], {}, 0, now)
    assert "📉 <b>−$4.00</b> in the last 24h" in text
    assert "Momentum $206.00 🔴 −4.00 🟢 +6.00" in text
    assert "Hold BTC $101.00 🟢 +1.00 🟢 +1.00" in text
    assert "1 of 1 strategies ahead of BTC" in text
    assert "Trades: 1 in 24h, 2 in total" in text
    # Narrow enough for a phone without sideways scrolling.
    table = text.split("<pre>")[1].split("</pre>")[0]
    assert max(map(len, table.splitlines())) <= 34


def test_breaker_trip_is_announced_and_reset_by_hand(bot, edit):
    edit("risk.yaml", "max_drawdown_halt: 0.30", "max_drawdown_halt: 0.02")
    at = START
    while not bot.said("trading halted"):
        bot.run(at)
        at += 4 * HOUR
        assert at < START + 90 * DAY
    name = next(n for n in ("tsmom_1d", "trend_4h") if bot.state(n)["engine"]["risk"]["halted"])
    assert not bot.run(at, reset_breaker=name)["errors"]
    assert bot.said("reset by hand")
    assert bot.state(name)["engine"]["risk"]["halted"] is None
    # The replay applies the reset at the same moment, so it still matches.
    for step in range(1, 30):
        assert not bot.run(at + step * 4 * HOUR)["errors"]


def test_resetting_an_unknown_strategy_fails(bot):
    assert "no such strategy" in bot.run(reset_breaker="nope")["errors"][0]


def test_kill_switch_stops_buying_and_replay_still_matches(bot, edit):
    for step in range(0, 10 * 24, 4):
        bot.run(START + step * HOUR)
    edit("risk.yaml", "trading_enabled: true", "trading_enabled: false")
    off = START + 10 * DAY
    for step in range(0, 20 * 24, 4):
        assert not bot.run(off + step * HOUR)["errors"]
    for name in ("tsmom_1d", "trend_4h"):
        late = [f for f in bot.state(name)["history"]["fills"] if pd.Timestamp(f["time"]) > off]
        assert all(f["side"] == "sell" for f in late)


def test_only_paper_mode_runs(bot, edit):
    edit("strategies/tsmom_1d.yaml", "mode: paper", "mode: live")
    result = bot.run()
    assert "not available" in result["errors"][0]
    assert "tsmom_1d" not in result["bars_processed"]


# --- S&P 500 comparison


def test_stock_prices_only_grow_and_skip_unfinished_sessions(tmp_path):
    path = tmp_path / "SPY.csv"
    stocks.update(path, pd.Timestamp("2025-12-03 15:00", tz="UTC"))  # Wednesday, market open
    before = stocks.load(path)
    assert before.index[-1] == pd.Timestamp("2025-12-02", tz="UTC")
    stocks.update(path, pd.Timestamp("2025-12-07 12:00", tz="UTC"))  # Sunday
    after = stocks.load(path)
    assert after.index[-1] == pd.Timestamp("2025-12-05", tz="UTC")
    pd.testing.assert_frame_equal(after.iloc[: len(before)], before)


def test_stock_value_reinvests_dividends_and_never_looks_ahead():
    days = pd.DatetimeIndex(["2025-12-01", "2025-12-02", "2025-12-03"], tz="UTC")
    prices = pd.DataFrame({"close": [100.0, 99.0, 108.9], "dividend": [0.0, 1.0, 0.0]}, index=days)
    times = pd.DatetimeIndex(["2025-12-02 21:00", "2025-12-03", "2025-12-04"], tz="UTC")
    assert stocks.value_at(prices, times).round(6).tolist() == [1.0, 1.0, 1.1]
    with pytest.raises(DataError):
        stocks.value_at(prices, pd.DatetimeIndex(["2025-12-01"], tz="UTC"))


def test_stock_index_gets_the_same_deposits(bot, edit):
    edit("paper.yaml", "enabled: false", "enabled: true")
    edit("paper.yaml", "day_of_month: 1", "day_of_month: 15")
    for day in range(0, 40, 3):
        bot.run(START + day * DAY)
    held = bot.account("btc_hold")
    curve = stock_index(bot.root, held).curve
    assert curve["contributed"].iloc[-1] == 200
    growth = curve["nav"].iloc[-1]
    late = curve["nav"][curve["contributed"] == 100].iloc[-1]  # value when the second $100 came
    assert curve["equity"].iloc[-1] == pytest.approx(100 * growth + 100 * growth / late)


def test_missing_stock_prices_never_stop_the_bot(bot, monkeypatch):
    def fail(start, now):
        raise DataError("S&P 500 prices: HTTPError")

    monkeypatch.setattr(stocks, "_fetch", fail)
    bot.run()
    result = bot.run(START + DAY + 8 * HOUR)
    assert result["errors"] == [] and "HTTPError" in result["sp500"]
    (text,) = bot.said("Good morning")
    assert "S&amp;P" not in text


# --- Account


def test_replay_notices_tampering(bot):
    for step in range(0, 20 * 24, 4):
        bot.run(START + step * HOUR)
    path = bot.root / "state" / "trend_4h.json"
    raw = json.loads(path.read_text())
    raw["engine"]["portfolio"]["cash"] += 1
    path.write_text(json.dumps(raw))
    result = bot.run(START + 20 * DAY)
    assert "replay differs" in result["errors"][0]
    gate = bot.state("runner")["gates"]["trend_4h"]
    assert not next(c for c in gate["checks"] if c["name"].startswith("Replay"))["passed"]


def test_new_version_starts_afresh_and_keeps_the_old_record(bot, edit):
    bot.run()
    edit("strategies/tsmom_1d.yaml", "version: v1", "version: v2")
    bot.run(START + DAY)
    assert (bot.root / "state" / "archive" / "tsmom_1d_v1.json").is_file()
    assert len(bot.state("tsmom_1d")["history"]["curve"]) == 1


def test_settings_cannot_change_under_the_same_version(bot, edit):
    bot.run()
    edit("costs.yaml", "slippage: 0.0005", "slippage: 0.0001")
    result = bot.run(START + DAY)
    assert all("give it a new version" in error for error in result["errors"])
    assert len(bot.state("tsmom_1d")["history"]["curve"]) == 1


def test_real_cost_uses_the_price_seen():
    # Bought 2 at a reference of 100 plus 0.05% slippage, when the market really asked 100.30.
    fill = {"side": "buy", "quantity": 2, "price": 100.05, "slippage": 0.10, "fee": 0.10}
    assert real_cost(fill | {"seen_price": 100.30}) == pytest.approx(0.10 + 0.60)
    sell = fill | {"side": "sell", "price": 99.95}
    assert real_cost(sell | {"seen_price": 99.70}) == pytest.approx(0.10 + 0.60)
    assert real_cost(fill | {"seen_price": None}) is None


# --- Feed


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr("bot.data.exchange.time.sleep", lambda seconds: None)
    return BarStore(tmp_path / "bars", FakeExchange(), "USD")


def test_feed_stores_closed_bars_only_and_round_trips(store):
    assert store.update("BTC", "4h", START).ready
    bars = store.load("BTC", "4h")
    assert bars.index[-1] + BAR_LENGTH["4h"] <= START
    expected = store.client.market["4h"]["BTC"].loc[bars.index]
    pd.testing.assert_frame_equal(bars, expected, check_exact=True, check_freq=False)


def test_first_seen_bars_are_never_rewritten(store):
    store.update("BTC", "4h", START)
    before = store.load("BTC", "4h")
    store.client.market["4h"]["BTC"]["close"] *= 1.0001
    store.client.now = START + 4 * HOUR
    store.update("BTC", "4h", store.client.now)
    after = store.load("BTC", "4h")
    assert len(after) == len(before) + 1
    assert after.iloc[:-1].equals(before)


def test_lost_history_is_an_error(store):
    store.update("BTC", "4h", START)
    store.client.now = START + 130 * DAY  # more than 720 bars later
    with pytest.raises(DataError, match="no longer available"):
        store.update("BTC", "4h", store.client.now)


def test_bar_missing_at_the_exchange_is_noted(store):
    store.update("BTC", "4h", START)
    store.client.hidden.add(("BTC", "4h", START.floor("4h")))
    store.client.now = START + 8 * HOUR
    result = store.update("BTC", "4h", store.client.now)
    assert result.ready and "no data for 1 bar(s)" in result.notes[0]
    store.client.now += 4 * HOUR
    assert store.update("BTC", "4h", store.client.now).notes == []


def test_late_bar_is_waited_for_then_reported(store):
    store.update("BTC", "4h", START)
    store.client.hidden.add(("BTC", "4h", START.floor("4h")))
    assert not store.update("BTC", "4h", START + 4 * HOUR).ready
    with pytest.raises(Unavailable, match="newest bar"):
        store.update("BTC", "4h", START + 6.5 * HOUR)


def test_corrupt_bars_are_refused_and_not_stored(store):
    store.update("BTC", "4h", START)
    before = store.load("BTC", "4h")
    store.client.market["4h"]["BTC"].loc[START.floor("4h"), "low"] = -1.0
    with pytest.raises(DataError, match="corrupt"):
        store.update("BTC", "4h", START + 4 * HOUR)
    assert store.load("BTC", "4h").equals(before)


# --- Gate

HEALTHY = {"failures": [], "replay_differences": 0, "explained_gaps": 0}


@pytest.fixture
def passing(root):
    """An account and BTC benchmark that meet every gate condition."""
    from bot.validation.suite import frozen_settings

    config, days = load_config(root), 100
    name, now = "tsmom_1d", START.floor("1D") + days * DAY
    (root / "reports").mkdir()
    evidence = {
        "verdict": "PAPER-TRADE",
        "frozen": frozen_settings(config, name),
        "expected_range": {
            "return_p5": [-0.10] * 365, "return_p50": [0.1] * 365, "return_p95": [0.40] * 365,
            "drawdown_p95": [-0.20] * 365,
        },
    }
    (root / "reports" / f"{name}_v1.json").write_text(json.dumps(evidence))

    def account(name, daily):
        result = PaperAccount(config, root / "state", name)
        result.started = START.floor("1D").isoformat()
        result.engine.last_bar = now - DAY
        nav = 1.0
        for day in range(days):
            nav *= 1 + daily[day % len(daily)]
            time = (START.floor("1D") + (day + 1) * DAY).isoformat()
            result.history["curve"].append([time, 100 * nav, nav, 0.0, 100.0])
        return result

    ours = account(name, [0.01, -0.007])
    ours.history["trades"] = [{}] * 25
    ours.history["fills"] = [
        {"side": "buy", "quantity": 1, "price": 100.05, "slippage": 0.05, "fee": 0.05,
         "seen_price": 100.06}
    ]
    btc = account("btc_hold", [0.02, -0.02])
    return lambda health=HEALTHY: evaluate(config, root, ours, btc, health, now), ours, btc


def failed(gate):
    return [check["name"] for check in gate["checks"] if not check["passed"]]


def test_gate_passes_when_everything_holds(passing):
    judge, *_ = passing
    gate = judge()
    assert failed(gate) == [] and gate["ready"] is True
    assert json.loads(json.dumps(gate)) == gate  # it is saved after every run


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda a: a.history["trades"].pop(), "Finished trades"),
        (lambda a: a.history["fills"][0].update(seen_price=100.5), "Real costs close to the model"),
        (lambda a: a.history["fills"].clear(), "Real costs close to the model"),
        (lambda a: a.history["curve"].pop(50), "No missed bars"),
        (lambda a: setattr(a.engine, "last_bar", a.engine.last_bar - 11 * DAY),
         "Days of paper trading"),
        (lambda a: a.history["curve"][50].__setitem__(2, 0.8), "Drop no worse than expected"),
        (lambda a: a.history["curve"][-1].__setitem__(2, 1.5), "Return within the expected range"),
        (lambda a: a.history["curve"][-1].__setitem__(1, 99.0), "Profit after costs"),
    ],
)
def test_gate_blocks_on_each_condition(passing, change, expected):
    judge, account, _ = passing
    change(account)
    gate = judge()
    assert expected in failed(gate) and not gate["ready"]


def test_gate_blocks_when_holding_btc_was_better(passing):
    judge, _, btc = passing
    for day, row in enumerate(btc.history["curve"]):
        row[2] = 1.01**day
    assert failed(judge()) == ["Better than holding BTC"]


def test_gate_blocks_on_poor_health(passing):
    judge, *_ = passing
    now = START.floor("1D") + 100 * DAY
    recent = {"failures": [{"time": (now - 27 * DAY).isoformat(), "errors": ["x"]}]}
    old = {"failures": [{"time": (now - 29 * DAY).isoformat(), "errors": ["x"]}]}
    assert failed(judge(HEALTHY | recent)) == ["No unexplained failures"]
    assert failed(judge(HEALTHY | old)) == []
    assert failed(judge(HEALTHY | {"replay_differences": 1})) == ["Replay matches paper trading"]


def test_gate_requires_a_passing_verdict_for_these_exact_settings(root, passing):
    judge, *_ = passing
    path = root / "reports" / "tsmom_1d_v1.json"
    good = json.loads(path.read_text())
    path.write_text(json.dumps(good | {"verdict": "NEEDS WORK"}))
    assert failed(judge()) == ["Validation verdict"]
    path.write_text(json.dumps(good | {"frozen": good["frozen"] | {"max_positions": 99}}))
    assert failed(judge()) == ["Validation verdict"]
    path.unlink()
    assert "Validation verdict" in failed(judge())


def test_gate_changes_are_announced_both_ways(bot, monkeypatch):
    bot.run()
    check = {"name": "Days", "detail": "90/90 days"}
    for ready, text in ((True, "READY FOR LIVE"), (False, "no longer ready")):
        gate = {"ready": ready, "checks": [check | {"passed": ready}]}
        monkeypatch.setattr(runner_module, "evaluate", lambda *a, g=gate: g)
        bot.telegram.sent.clear()
        bot.run(START + pd.Timedelta(minutes=5))
        bot.run(START + pd.Timedelta(minutes=10))
        assert len(bot.said(text)) == 2  # one per strategy, not repeated


# --- Telegram


def test_token_never_appears_in_errors(monkeypatch):
    def fail(url, **kwargs):
        raise requests.ConnectionError(f"failed for {url}")

    monkeypatch.setattr(requests, "post", fail)
    with pytest.raises(TelegramError) as caught:
        Telegram("SECRET", "1").send("hi")
    assert "SECRET" not in str(caught.value) and caught.value.__suppress_context__


def test_long_messages_are_split(monkeypatch):
    sent = []

    class Response:
        ok, status_code = True, 200

    monkeypatch.setattr(
        requests, "post", lambda url, json, timeout: sent.append(json["text"]) or Response()
    )
    Telegram("t", "1").send("x" * 9000)
    assert "".join(sent) == "x" * 9000 and max(map(len, sent)) <= 4096


def test_unreadable_formatting_is_sent_as_plain_text(monkeypatch):
    sent = []

    class Response:
        def __init__(self, json):
            self.ok = "parse_mode" not in json
            self.status_code = 200 if self.ok else 400

    monkeypatch.setattr(
        requests, "post", lambda url, json, timeout: sent.append(json) or Response(json)
    )
    Telegram("t", "1").send("<b>hi", rich=True, link="https://example.com")
    assert len(sent) == 2 and "parse_mode" not in sent[1] and "reply_markup" in sent[1]


def test_market_line_explains_waiting_in_cash():
    from bot.runtime.messages import market_line

    falling = pd.Series([100.0] * 199 + [68.0])
    assert "below its 200-day average" in market_line(falling) and "in cash" in market_line(falling)
    assert "above" in market_line(pd.Series([100.0] * 199 + [130.0]))
    assert market_line(pd.Series([100.0] * 50)) is None
