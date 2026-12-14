import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from helpers import find_lookahead, make_market

from bot.cli import main
from bot.config import ConfigError, load_config
from bot.data import history
from bot.engine.backtest import run_backtest
from bot.strategies import indicators
from bot.strategies.base import View
from bot.strategies.daily_trend import breakout_state
from bot.strategies.registry import BASELINES, STRATEGIES, create

NOW = pd.Timestamp("2024-06-01", tz="UTC")


# The rules are tested with fixed parameters, so that tuning the config can't break these tests.
PARAMS = {
    "trend_4h": {
        "donchian_entry": 20, "donchian_exit": 10, "ema_period": 100, "atr_period": 14,
        "atr_stop_mult": 3.0, "risk_per_trade": 0.02, "max_position_pct": 0.35,
    },
    "meanrev_1h": {
        "entry": "either", "bb_period": 20, "bb_std": 2.5, "rsi_period": 2, "rsi_entry": 10,
        "regime_sma_days": 200, "time_stop_hours": 48, "atr_period": 14, "atr_stop_mult": 2.5,
        "position_pct": 0.25,
    },
    "rotation_1d": {
        "momentum_days": 45, "volatility_days": 45, "top_n": 3, "rank_buffer": 1,
        "min_momentum": 0.0, "invested": 1.0, "regime_sma_days": 0, "rebalance_band": 0.10,
    },
    "ensemble_1d": {
        "speed": 1.0, "volatility_days": 90, "target_volatility": 0.4, "max_coins": 3,
        "rebalance_band": 0.1,
    },
    "tsmom_1d": {"momentum_days": 28, "hold_days": 5},
    "slowtrend_1d": {"average_days": 100, "band": 0.02},
    "pullback_1d": {
        "trend_days": 200, "rsi_period": 2, "rsi_entry": 10, "exit_days": 5, "max_days": 10,
        "position_pct": 0.25,
    },
    "squeeze_1d": {
        "band_days": 20, "band_width": 2.0, "quiet_days": 180, "quiet_share": 0.25,
        "position_pct": 0.25,
    },
    "volmom_1d": {"momentum_days": 28, "volume_days": 28, "volume_base_days": 90},
}


@pytest.fixture
def config(root):
    loaded = load_config()
    strategies = {
        name: dataclasses.replace(settings, params=PARAMS[name])
        for name, settings in loaded.strategies.items()
    }
    return dataclasses.replace(loaded, strategies=strategies)


@pytest.mark.parametrize("name", STRATEGIES)
def test_shipped_settings_have_no_lookahead(root, name):
    shipped = load_config()
    strategy = create(shipped, name)
    assert find_lookahead(lambda: create(shipped, name), market_for(strategy, 300)) is None


def market_for(strategy, days=400, seed=0):
    """Synthetic bars for every timeframe the strategy needs, covering the same dates."""
    market = {}
    for timeframe, coins in strategy.data_needs().items():
        per_day = {"1h": 24, "4h": 6, "1d": 1}[timeframe]
        volatility = 0.04 / per_day**0.5
        market |= make_market(days * per_day, coins, timeframe, seed, volatility)
    # Daily bars get an uptrend so that bull-market filters open.
    for bars in market.get("1d", {}).values():
        growth = np.exp(0.006 * np.arange(len(bars)))
        for column in ("open", "high", "low", "close"):
            bars[column] *= growth
    return market


def position(entry_price=100.0, highest=100.0, hours=1, **memo):
    entered = NOW - pd.Timedelta(hours=hours)
    return SimpleNamespace(
        entry_price=entry_price, highest_close=highest, entry_time=entered, memo=memo
    )


def view(coins=("BTC",), weights=None, **features):
    """Features are given as one value for every coin, or a tuple with one per coin."""
    features.setdefault("allowed", 1.0)
    values = {
        name: dict(zip(coins, value if isinstance(value, tuple) else (value,) * len(coins)))
        for name, value in features.items()
    }
    return View(NOW, tuple(coins), values, weights or {})


# --- All strategies


@pytest.mark.parametrize("name", [*STRATEGIES, *BASELINES])
def test_no_lookahead(config, name):
    strategy = create(config, name)
    days = 260 if name == "meanrev_1h" else 400
    assert find_lookahead(lambda: create(config, name), market_for(strategy, days)) is None


@pytest.mark.parametrize("name", STRATEGIES)
def test_live_window_gives_the_same_decisions(config, name):
    """Kraken only serves the last 720 bars, so decisions must not need more than that."""
    strategy = create(config, name)
    market = market_for(strategy, 900 if strategy.timeframe == "1d" else 400)
    decided = 0
    own = market[strategy.timeframe]["BTC"].index
    for cut in np.random.default_rng(0).integers(max(730, int(len(own) * 0.6)), len(own), 60):
        now = own[cut]
        full = {
            tf: {c: bars[bars.index + (own[1] - own[0] if tf == strategy.timeframe
                                       else pd.Timedelta(days=1)) <= now]
                 for c, bars in coins.items()}
            for tf, coins in market.items()
        }
        recent = {tf: {c: b.iloc[-720:] for c, b in coins.items()} for tf, coins in full.items()}
        a, b = strategy.generate_signals(full, {}), strategy.generate_signals(recent, {})
        assert list(a) == list(b)
        assert [t.weight for t in a.values()] == pytest.approx([t.weight for t in b.values()])
        decided += len(a)
    assert decided > 0


@pytest.mark.parametrize("name", STRATEGIES)
def test_trades_within_limits(config, name):
    strategy = create(config, name)
    market = market_for(strategy)
    index = market[strategy.timeframe]["BTC"].index
    run = run_backtest(config, name, market, index[0].date(), index[-1].date(), breaker=False)
    assert len(run.journal.trades) > 5
    assert (run.journal.curve["cash"] >= 0).all()
    assert run.engine.risk.halted is None


def test_wrong_parameters_are_rejected(config):
    with pytest.raises(ConfigError, match="typo"):
        create(config, "trend_4h", {"typo": 1})
    with pytest.raises(ConfigError, match="negative"):
        create(config, "trend_4h", {"ema_period": -1})
    with pytest.raises(ConfigError, match="entry"):
        create(config, "meanrev_1h", {"entry": "vibes"})


# --- Indicators


def test_indicators_on_known_values():
    bars = pd.DataFrame({"high": [2.0, 4, 3, 5], "low": [1.0, 2, 2, 1], "close": [1.5, 3, 2, 4]})
    assert indicators.prior_high(bars, 2).tolist()[2:] == [4, 4]  # excludes the bar itself
    assert indicators.prior_low(bars, 2).tolist()[2:] == [1, 2]
    # True ranges 1, 2.5, 1, 4 smoothed with weight 1/2.
    assert indicators.atr(bars, 2).tolist()[1:] == pytest.approx([1.75, 1.375, 2.6875])
    assert indicators.ema(bars["close"], 3).tolist()[2:] == pytest.approx([2.125, 3.0625])
    assert indicators.rsi(pd.Series([1.0, 2, 3, 4]), 2).iloc[-1] == 100
    assert indicators.rsi(pd.Series([4.0, 3, 2, 1]), 2).iloc[-1] == 0


# --- trend_4h


def trend_view(**changes):
    return view(**({"close": 110.0, "high": 105.0, "low": 90.0, "ema": 100.0, "atr": 2.2} | changes))


def test_trend_entry_and_size(config):
    trend = create(config, "trend_4h")
    target = trend.decide(trend_view(), {})["BTC"]
    assert target.weight == pytest.approx(0.02 / (3 * 2.2 / 110))  # 2% risk / 6% stop
    assert trend.decide(trend_view(atr=0.5), {})["BTC"].weight == 0.35  # capped
    assert trend.decide(trend_view(close=104.0), {}) == {}  # no breakout
    assert trend.decide(trend_view(ema=120.0), {}) == {}  # below the EMA
    assert trend.decide(trend_view(ema=float("nan")), {}) == {}  # not enough history


def test_trend_exits(config):
    trend = create(config, "trend_4h")
    held = {"BTC": position(highest=120.0, atr=2.0)}  # stop at 120 - 3 * 2 = 114
    assert trend.decide(trend_view(close=115.0), held) == {}
    assert trend.decide(trend_view(close=113.0), held)["BTC"].reason == "trailing stop"
    assert "low" in trend.decide(trend_view(close=115.0, low=116.0), held)["BTC"].reason


def test_trend_takes_strongest_breakouts_first(config):
    both = view(("BTC", "ETH"), close=(106.0, 115.0), high=105.0, low=90.0, ema=100.0, atr=2.0)
    assert list(create(config, "trend_4h").decide(both, {})) == ["ETH", "BTC"]


# --- meanrev_1h


def dip(**changes):
    base = {"close": 95.0, "mean": 100.0, "stretch": -3.0, "rsi": 5.0, "atr": 1.0, "bull": 1.0}
    return view(**(base | changes))


def test_meanrev_entry_rules(config):
    either = create(config, "meanrev_1h")
    assert either.decide(dip(), {})["BTC"].weight == 0.25
    assert either.decide(dip(bull=0.0), {}) == {}
    assert either.decide(dip(bull=float("nan")), {}) == {}
    assert either.decide(dip(stretch=-1.0, rsi=50.0), {}) == {}
    assert "BTC" in either.decide(dip(stretch=-1.0), {})
    assert create(config, "meanrev_1h", {"entry": "bollinger"}).decide(dip(stretch=-1.0), {}) == {}
    assert create(config, "meanrev_1h", {"entry": "rsi"}).decide(dip(rsi=50.0), {}) == {}


def test_meanrev_exits(config):
    meanrev = create(config, "meanrev_1h")
    held = {"BTC": position(entry_price=96.0, hours=10, atr=1.0)}  # stop at 93.5
    assert meanrev.decide(dip(), held) == {}
    assert meanrev.decide(dip(close=101.0), held)["BTC"].reason == "back above average"
    assert meanrev.decide(dip(close=93.0), held)["BTC"].reason == "stop loss"
    old = {"BTC": position(entry_price=96.0, hours=48, atr=1.0)}
    assert meanrev.decide(dip(), old)["BTC"].reason == "time limit"
    assert meanrev.decide(dip(bull=0.0), held) == {}  # regime only gates entries


# --- rotation_1d

ALL = ("BTC", "ETH", "SOL", "XRP", "ADA", "DOGE")


def ranking(momentum=0.1, score=(6.0, 5.0, 4.0, 3.0, 2.0, 1.0), **kwargs):
    return view(ALL, momentum=momentum, score=score, **kwargs)


def test_rotation_holds_top_three(config):
    targets = create(config, "rotation_1d").decide(ranking(), {})
    assert list(targets) == ["BTC", "ETH", "SOL"]
    assert all(t.weight == pytest.approx(1 / 3) for t in targets.values())


def test_rotation_leaves_slots_in_cash_without_momentum(config):
    momentum = (0.1, -0.1, -0.1, -0.1, -0.1, -0.1)
    held = {"ETH": position()}
    targets = create(config, "rotation_1d").decide(ranking(momentum), held)
    assert {c: round(t.weight, 2) for c, t in targets.items()} == {"ETH": 0.0, "BTC": 0.33}
    assert targets["ETH"].reason == "momentum turned negative"


def test_rotation_bull_market_filter_and_partial_investment(config):
    rotation = create(config, "rotation_1d", {"invested": 0.5})
    assert [t.weight for t in rotation.decide(ranking(), {}).values()] == pytest.approx([1 / 6] * 3)
    held = {"BTC": position()}
    assert rotation.decide(ranking(allowed=0.0), {}) == {}
    assert rotation.decide(ranking(allowed=0.0), held)["BTC"].weight == 0

    filtered = lambda: create(config, "rotation_1d", {"regime_sma_days": 200})
    market = market_for(filtered())
    btc = market["1d"]["BTC"]["close"]
    allowed = filtered().prepare(market)["allowed"]["ADA"]
    assert (allowed == 1).equals(btc > btc.rolling(200).mean())
    assert find_lookahead(filtered, market) is None


def test_rotation_rank_buffer(config):
    rotation = create(config, "rotation_1d")
    thirds = lambda *coins: dict.fromkeys(coins, 1 / 3)
    fourth = {c: position() for c in ("BTC", "ETH", "XRP")}
    assert rotation.decide(ranking(weights=thirds(*fourth)), fourth) == {}  # rank 4 is kept
    fifth = {c: position() for c in ("BTC", "ETH", "ADA")}
    targets = rotation.decide(ranking(weights=thirds(*fifth)), fifth)
    assert set(targets) == {"ADA", "SOL"} and targets["ADA"].weight == 0


def test_rotation_resizes_only_outside_the_band(config):
    rotation = create(config, "rotation_1d")
    held = {c: position() for c in ("BTC", "ETH", "SOL")}
    near = {"BTC": 0.40, "ETH": 0.30, "SOL": 0.30}
    far = {"BTC": 0.50, "ETH": 0.25, "SOL": 0.25}
    assert rotation.decide(ranking(weights=near), held) == {}
    assert list(rotation.decide(ranking(weights=far), held)) == ["BTC"]


# --- Daily trend strategies and pullback


def test_breakout_model_follows_its_stop():
    close = pd.Series([10.0, 9, 11, 14, 13, 12, 10, 9, 12])
    # 3-day channel. Long at the 11 high; stop rises to 12.0 at 14, then 12.5: 12 is below it.
    assert breakout_state(close, 3).tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 1]


def test_ensemble_sizes_by_votes_and_volatility(config):
    ensemble = create(config, "ensemble_1d")
    coins = ("BTC", "ETH", "SOL", "XRP")
    seen = view(coins, votes=(1.0, 2 / 3, 1.0, 0.0), volatility=(0.4, 0.8, 0.8, 0.5))
    targets = ensemble.decide(seen, {"XRP": position()})
    assert targets["XRP"].weight == 0 and targets["XRP"].reason == "trend ended"
    assert targets["BTC"].weight == pytest.approx(1 / 3)
    assert targets["SOL"].weight == pytest.approx(1 / 6)
    assert targets["ETH"].weight == pytest.approx(1 / 9)


def test_monthly_momentum_holds_for_a_minimum_time(config):
    tsmom = create(config, "tsmom_1d")
    falling = view(rising=0.0, falling=1.0)
    assert tsmom.decide(view(rising=1.0, falling=0.0), {})["BTC"].weight == pytest.approx(1 / 6)
    assert tsmom.decide(falling, {"BTC": position(hours=24 * 4)}) == {}
    assert tsmom.decide(falling, {"BTC": position(hours=24 * 5)})["BTC"].weight == 0


def test_slow_trend_ignores_small_moves_around_the_average(config):
    slow = create(config, "slowtrend_1d")
    flat = np.r_[np.full(150, 100.0), 101.0, 103.0, 99.5, 97.0]
    index = pd.date_range("2024-01-01", periods=len(flat), tz="UTC")
    bars = {c: pd.DataFrame({"close": flat}, index=index) for c in slow.coins}
    features = slow.prepare({"1d": bars})
    assert features["above"]["BTC"].iloc[-4:].tolist() == [0, 1, 0, 0]
    assert features["below"]["BTC"].iloc[-4:].tolist() == [0, 0, 0, 1]


def test_pullback_rules(config):
    pullback = create(config, "pullback_1d")
    signal = {"close": 95.0, "trend": 80.0, "short": 100.0, "rsi": 5.0}
    assert pullback.decide(view(**signal), {})["BTC"].weight == 0.25
    assert pullback.decide(view(**signal | {"trend": 99.0}), {}) == {}
    assert pullback.decide(view(**signal | {"rsi": 20.0}), {}) == {}
    assert pullback.decide(view(**signal), {"BTC": position()}) == {}
    assert pullback.decide(view(**signal | {"close": 101.0}), {"BTC": position()})["BTC"].weight == 0
    late = {"BTC": position(hours=240)}
    assert pullback.decide(view(**signal), late)["BTC"].reason == "time limit"


# --- Baselines


def test_equal_weight_invests_deposits(root, edit):
    edit("paper.yaml", "enabled: false", "enabled: true")
    config = load_config()
    market = market_for(create(config, "equal_weight"), days=100)
    index = market["1d"]["BTC"].index
    journal = run_backtest(config, "equal_weight", market, index[0].date(), index[-1].date()).journal
    assert journal.curve["contributed"].iloc[-1] == 400
    assert journal.curve["cash"].iloc[-1] < 0.1 * journal.curve["equity"].iloc[-1]


def test_cash_stays_flat(config):
    market = market_for(create(config, "cash"), days=50)
    index = market["1d"]["BTC"].index
    journal = run_backtest(config, "cash", market, index[0].date(), index[-1].date()).journal
    assert journal.fills == [] and (journal.curve["nav"] == 1).all()


# --- The backtest command


@pytest.fixture
def stored(root, config):
    """Synthetic history in the cache, and an empty experiment log."""
    market = market_for(create(config, "trend_4h"), days=200)
    for coin, bars in market["4h"].items():
        path = history.cache_path(root, "binance", coin, "USDT", "4h")
        path.parent.mkdir(parents=True, exist_ok=True)
        bars.index = bars.index - pd.Timedelta(days=1000)  # into the in-sample period
        bars.to_parquet(path)
    (root / "research").mkdir()
    log = root / "research" / "EXPERIMENTS.md"
    log.write_text("# Log\n\n|---|\n\n## Holdout evaluations\n\nkeep me\n")
    return log


def test_backtest_command_logs_each_experiment_once(stored, capsys):
    for _ in range(2):
        assert main(["backtest", "--strategy", "trend_4h"]) == 0
    assert main(["--cost-profile", "kraken", "backtest", "--strategy", "trend_4h"]) == 0
    out = json.loads(capsys.readouterr().out.splitlines()[0])
    assert out["results"]["trend_4h"]["trades"] > 0
    text = stored.read_text()
    assert text.count("| trend_4h |") == 2 and "| E2 |" in text
    assert text.index("| E2 |") < text.index("## Holdout") and "keep me" in text


def test_backtest_command_refuses_the_holdout(stored, capsys):
    assert main(["backtest", "--strategy", "trend_4h", "--end", "2024-01-01"]) == 1
    assert "holdout" in json.loads(capsys.readouterr().out)["error"]
    assert "| E1 |" not in stored.read_text()


def test_squeeze_needs_both_quiet_and_breakout(config):
    strategy = create(config, "squeeze_1d")
    market = make_market(400, strategy.coins, "1d", volatility=0.0)
    days = np.arange(400)
    rng = np.random.default_rng(1)
    # Lively for 300 days, then calm for 60, then a jump. ETH got livelier before its jump.
    noise = rng.normal(0, 0.03, 400)
    calm = np.where((days >= 300) & (days < 360), noise / 10, noise)
    for coin, moves in (("BTC", calm), ("ETH", np.where(days >= 300, 2 * noise, noise))):
        moves = moves.copy()
        moves[360:] = 0.0
        moves[360] = 0.15
        market["1d"][coin]["close"] = 100 * np.exp(moves.cumsum())
    enter = strategy.prepare(market)["enter"].iloc[360]
    assert enter["BTC"] == 1 and enter["ETH"] == 0

    v = view(("BTC", "ETH"), enter=(1.0, 0.0), leave=(0.0, 1.0), strength=(3.0, 0.0))
    targets = strategy.decide(v, {"ETH": position()})
    assert targets["BTC"].weight == 0.25 and targets["ETH"].weight == 0


def test_volume_momentum_needs_rising_volume_to_buy(config):
    strategy = create(config, "volmom_1d")
    market = make_market(200, strategy.coins, "1d", volatility=0.0)
    rising = 100 * 1.01 ** np.arange(200)
    for coin in ("BTC", "ETH"):
        market["1d"][coin]["close"] = rising
    market["1d"]["BTC"]["volume"] = np.linspace(1, 3, 200)
    market["1d"]["ETH"]["volume"] = np.linspace(3, 1, 200)
    last = {k: t.iloc[-1] for k, t in strategy.prepare(market).items()}
    assert last["enter"]["BTC"] == 1 and last["enter"]["ETH"] == 0
    assert last["leave"]["ETH"] == 0  # falling volume alone is no reason to sell
