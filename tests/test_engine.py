import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from helpers import (
    COINS,
    Busy,
    NormalisesOnAllData,
    PeeksAtNextClose,
    Scripted,
    find_lookahead,
    make_market,
)

from bot.config import Deposits, StrategyConfig, load_config
from bot.data import BAR_LENGTH
from bot.engine.engine import deposits_due, paper_engine
from bot.engine.orders import Side
from bot.strategies.base import known_at_close

FOUR_HOURS = pd.Timedelta(hours=4)


@pytest.fixture
def build(root):
    """Make an engine: `build(strategy, fee=..., limits=..., risk=..., deposits=...)`."""

    def _build(strategy, fee=0.0025, slippage=0.0005, deposits=None, positions=4, **risk):
        config = load_config()
        hard = {k: risk.pop(k) for k in list(risk) if hasattr(config.risk.hard_limits, k)}
        limits = dataclasses.replace(config.risk.hard_limits, **hard)
        config = dataclasses.replace(
            config,
            costs=dataclasses.replace(config.costs, taker_fee=fee, slippage=slippage),
            risk=dataclasses.replace(config.risk, hard_limits=limits, **risk),
            account=dataclasses.replace(
                config.account, deposits=deposits or config.account.deposits
            ),
        )
        settings = None
        if not strategy.is_baseline:
            settings = StrategyConfig("t", "v1", "paper", strategy.timeframe, positions, 1.0, {})
        return paper_engine(config, strategy, settings)

    return _build


# --- Look-ahead


def test_honest_strategy_has_no_lookahead():
    assert find_lookahead(Busy, make_market()) is None


@pytest.mark.parametrize("cheat", [PeeksAtNextClose, NormalisesOnAllData])
def test_lookahead_check_catches_cheats(cheat):
    assert find_lookahead(cheat, make_market()) is not None


def test_engine_outcome_does_not_depend_on_the_future(build):
    market = make_market()
    cut = 250
    past = {"4h": {coin: bars.iloc[:cut] for coin, bars in market["4h"].items()}}
    full, short = build(Busy()).advance(market), build(Busy()).advance(past)
    pd.testing.assert_frame_equal(full.curve.iloc[:cut], short.curve)
    assert full.fills[: len(short.fills)] == short.fills and len(short.fills) > 50


def test_daily_values_reach_hourly_bars_only_after_the_day_closes():
    days = pd.date_range("2024-01-01", periods=3, freq="1D", tz="UTC")
    hours = pd.date_range("2024-01-01", periods=72, freq="1h", tz="UTC")
    aligned = known_at_close(pd.Series([1.0, 2.0, 3.0], index=days), "1d", hours, "1h")
    assert aligned.iloc[:23].isna().all()
    assert aligned.iloc[23] == 1.0  # the 23:00 bar closes at midnight, together with the day
    assert aligned.iloc[46] == 1.0 and aligned.iloc[47] == 2.0


# --- Fills


def test_fills_at_next_open_plus_costs(build):
    market = make_market()
    journal = build(Scripted({10: {"BTC": 0.4}, 20: {"BTC": 0.0}})).advance(market)
    btc = market["4h"]["BTC"]
    buy, sell = journal.fills
    assert (buy.time, sell.time) == (btc.index[11], btc.index[21])
    assert buy.price == pytest.approx(btc["open"].iloc[11] * 1.0005)
    assert sell.price == pytest.approx(btc["open"].iloc[21] * 0.9995)
    assert buy.value + buy.fee == pytest.approx(40)  # 40% of $100, fee included
    assert buy.fee == pytest.approx(buy.value * 0.0025)

    (trade,) = journal.trades
    assert trade.pnl == pytest.approx(journal.curve["equity"].iloc[-1] - 100)
    raw_move = btc["open"].iloc[21] - btc["open"].iloc[11]
    assert trade.pnl_before_costs == pytest.approx(trade.quantity * raw_move)


def test_never_fills_at_the_signal_bar(build):
    market = make_market()
    journal = build(Busy()).advance(market)
    assert len(journal.fills) > 100
    for fill in journal.fills:
        assert fill.time >= fill.order.decided_at
        bars = market["4h"][fill.order.coin]
        sign = 1 if fill.order.side is Side.BUY else -1
        assert fill.price == pytest.approx(bars.at[fill.time, "open"] * (1 + sign * 0.0005))


def test_order_waits_out_an_outage(build):
    """BTC has no bar right after the decision, so it fills at its next one."""
    market = make_market()
    btc = market["4h"]["BTC"]
    market["4h"]["BTC"] = btc.drop(btc.index[11:13])
    (fill,) = build(Scripted({10: {"BTC": 0.4}}, baseline=True)).advance(market).fills
    assert fill.time == btc.index[13]


def test_small_orders_are_skipped_and_logged_once(build):
    journal = build(Scripted({n: {"BTC": 0.05} for n in range(10, 30)})).advance(make_market())
    assert journal.fills == []
    assert [e.text for e in journal.events] == ["buy skipped: below the $10 minimum order size"]


def test_sale_proceeds_fund_buys_at_the_same_open(build):
    script = {10: {"BTC": 1.0}, 20: {"ETH": 1.0, "BTC": 0.0}}
    journal = build(Scripted(script, baseline=True)).advance(make_market())
    assert [(f.order.coin, f.order.side) for f in journal.fills] == [
        ("BTC", "buy"), ("BTC", "sell"), ("ETH", "buy"),
    ]
    assert journal.fills[1].time == journal.fills[2].time


# --- Accounting


def test_books_balance_on_every_bar(build):
    """Rebuild cash and holdings from the fills alone and compare with the engine's equity."""
    market = make_market(periods=1500)
    deposits = Deposits(True, 100.0, 1)
    journal = build(Busy(), deposits=deposits, max_drawdown_halt=1.0).advance(market)
    assert len(journal.fills) > 300 and len(journal.trades) > 50
    by_time = {}
    for fill in journal.fills:
        by_time.setdefault(fill.time, []).append(fill)
    held = dict.fromkeys(COINS, 0.0)
    flows = 0.0
    for closed_at, row in journal.curve.iterrows():
        bar = closed_at - FOUR_HOURS
        for fill in by_time.get(bar, []):
            buy = fill.order.side is Side.BUY
            held[fill.order.coin] += fill.quantity if buy else -fill.quantity
            flows += (-fill.value if buy else fill.value) - fill.fee
        cash = row["contributed"] + flows
        value = sum(q * market["4h"][c].at[bar, "close"] for c, q in held.items())
        assert row["cash"] == pytest.approx(cash, abs=1e-6)
        assert row["equity"] == pytest.approx(cash + value, abs=1e-6)
        assert row["cash"] >= 0 and min(held.values()) >= -1e-9


def test_deposits_do_not_change_performance(build):
    """Deposits buy units at the current price, so they leave the value per unit alone."""
    market = make_market()
    funded = build(Scripted({}), deposits=Deposits(True, 100.0, 1)).advance(market)
    assert funded.curve["contributed"].iloc[-1] == 300  # start, 1 February, 1 March
    assert (funded.curve["nav"] == 1).all()

    script = {5: {"BTC": 1.0}}
    funded = build(Scripted(script, baseline=True), deposits=Deposits(True, 100.0, 1))
    curve = funded.advance(market).curve
    jump = curve["contributed"].diff() > 0
    prices = market["4h"]["BTC"]
    for closed_at in curve.index[jump]:
        bar = closed_at - FOUR_HOURS
        i = curve.index.get_loc(closed_at)
        # Cash arrived at the open, so only the old holding earned the overnight gap.
        before = curve.iloc[i - 1]
        units = (before["equity"] - before["cash"]) / prices["close"].loc[:bar].iloc[-2]
        at_open = before["cash"] + units * prices.at[bar, "open"]
        at_close = before["cash"] + units * prices.at[bar, "close"]
        expected = before["nav"] * at_open / before["equity"]
        expected *= (at_close + 100) / (at_open + 100)
        assert curve["nav"].iloc[i] == pytest.approx(expected)


def test_deposit_schedule():
    deposits = Deposits(True, 100.0, 1)
    due = lambda a, b: deposits_due(deposits, pd.Timestamp(a), pd.Timestamp(b))
    assert due("2024-01-31 20:00", "2024-02-01 00:00") == 1
    assert due("2024-02-01 00:00", "2024-02-01 04:00") == 0
    assert due("2024-01-15", "2024-04-02") == 3  # missed runs catch up
    assert deposits_due(deposits, None, pd.Timestamp("2024-02-01")) == 0
    assert deposits_due(Deposits(False, 100.0, 1), pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-01")) == 0


# --- Idempotency and resuming


def test_running_twice_changes_nothing(build):
    market = make_market()
    engine = build(Busy())
    engine.advance(market)
    before = json.dumps(engine.to_dict())
    again = engine.advance(market)
    assert again.fills == [] and again.curve_rows == [] and again.events == []
    assert json.dumps(engine.to_dict()) == before


def test_saving_and_resuming_matches_one_run(build):
    """Irregular runs with state saved as JSON in between, as the hourly job will do."""
    market = make_market(periods=600)
    deposits = Deposits(True, 100.0, 1)
    whole = build(Busy(), deposits=deposits).advance(market)

    index = market["4h"]["BTC"].index
    saved, fills, trades, events, curve = None, [], [], [], []
    position = 0
    rng = np.random.default_rng(1)
    while position < len(index):
        position += int(rng.integers(0, 9))  # sometimes nothing new, sometimes a backlog
        engine = build(Busy(), deposits=deposits)
        if saved:
            engine.restore(json.loads(saved))
        seen = {"4h": {c: bars.iloc[: position or 1] for c, bars in market["4h"].items()}}
        part = engine.advance(seen)
        saved = json.dumps(engine.to_dict())
        fills += part.fills
        trades += part.trades
        events += part.events
        curve += part.curve_rows
    assert fills == whole.fills and trades == whole.trades and events == whole.events
    assert curve == whole.curve_rows and len(fills) > 100


def test_start_and_end_limit_trading(build):
    market = make_market()
    index = market["4h"]["BTC"].index
    journal = build(Busy()).advance(market, start=index[100], end=index[200])
    assert journal.curve.index[0] == index[100] + BAR_LENGTH["4h"]
    assert len(journal.curve) == 100
    assert min(f.time for f in journal.fills) > index[100]


# --- Risk limits


def falling_market(drop: float, at: int = 20):
    """Flat prices, then every bar from `at` falls by `drop`."""
    market = make_market(periods=60, volatility=0.0)
    for bars in market["4h"].values():
        path = 100 * np.r_[np.ones(at), (1 - drop) ** np.arange(1, 60 - at + 1)]
        bars["close"] = path
        bars["open"] = np.r_[100, path[:-1]]
    return market


def half_each(*bars):
    return Scripted({n: {"BTC": 0.5, "ETH": 0.5} for n in bars})


def test_drawdown_breaker_blocks_buys_until_reset(build):
    market = falling_market(0.04)
    strategy = half_each(5)
    strategy.script |= {40: {"BTC": 0.0}, 45: {"SOL": 0.4}, 50: {"SOL": 0.4}}
    engine = build(strategy, max_daily_loss_strategy=1.0)
    end = market["4h"]["BTC"].index[48]
    journal = engine.advance(market, end=end)
    alerts = [e for e in journal.events if e.alert]
    assert len(alerts) == 1 and "drawdown of 3" in alerts[0].text
    assert "SOL" not in {f.order.coin for f in journal.fills}  # buying blocked
    assert any(f.order.side is Side.SELL for f in journal.fills)  # selling still works

    engine.risk.reset()
    after = engine.advance(market)
    assert [f.order.coin for f in after.fills] == ["SOL"]


def test_daily_loss_pauses_buying_for_the_day(build):
    market = falling_market(0.0)
    for bars in market["4h"].values():
        bars.iloc[20:, :4] *= 0.8  # one 20% crash at bar 20: 2024-01-04 08:00
    strategy = half_each(5)
    strategy.script |= {20: {"BTC": 0.0}, 21: {"SOL": 0.3}, 24: {"SOL": 0.3}}
    journal = build(strategy).advance(market)
    (alert,) = [e.text for e in journal.events if e.alert]
    assert alert.startswith("buying paused until tomorrow: lost 20")
    sol = [f for f in journal.fills if f.order.coin == "SOL"]
    assert len(sol) == 1 and sol[0].time == market["4h"]["SOL"].index[25]


def test_kill_switch_blocks_buys_only(build):
    market = make_market()
    engine = build(Scripted({5: {"BTC": 0.4}, 20: {"BTC": 0.0}, 30: {"ETH": 0.4}}))
    index = market["4h"]["BTC"].index
    engine.advance(market, end=index[10])
    engine.risk.risk = dataclasses.replace(engine.risk.risk, trading_enabled=False)
    journal = engine.advance(market)
    assert [(f.order.coin, f.order.side) for f in journal.fills] == [("BTC", "sell")]
    assert "kill switch" in journal.events[0].text


def test_position_and_exposure_caps(build):
    everything = Scripted({5: {"BTC": 0.4, "ETH": 0.4, "SOL": 0.4}})
    capped = build(everything, positions=2).advance(make_market())
    assert {f.order.coin for f in capped.fills} == {"BTC", "ETH"}
    full = build(everything).advance(make_market())
    assert sum(f.value + f.fee for f in full.fills) <= 100 + 1e-9
    assert full.fills[-1].order.spend == pytest.approx(20)  # trimmed from 40 to fit


def test_oversized_order_halts_the_strategy(build):
    journal = build(Scripted({5: {"BTC": 0.9}, 10: {"ETH": 0.3}})).advance(make_market())
    assert journal.fills == []
    assert "90% of equity" in journal.events[0].text and journal.events[0].alert


def test_runaway_ordering_halts_the_strategy(build):
    script = {n: {"BTC": 0.4 if n % 2 else 0.0} for n in range(5, 50)}
    strategy = Scripted(script, timeframe="1h")
    engine = build(strategy, max_orders_per_hour=1)
    market = make_market(timeframe="1h")
    journal = engine.advance(market)
    assert engine.risk.halted is None  # one order an hour is allowed
    script = {5: {"BTC": 0.3, "ETH": 0.3}}
    engine = build(Scripted(script, timeframe="1h"), max_orders_per_hour=1)
    journal = engine.advance(market)
    assert len(journal.fills) == 1 and "orders in an hour" in engine.risk.halted
