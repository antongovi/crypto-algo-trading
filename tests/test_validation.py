import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import make_market

from bot.cli import main
from bot.config import ConfigError, load_config
from bot.data import history
from bot.reporting import regime
from bot.reporting.experiments import read_experiments
from bot.validation import jitter, monte_carlo, suite
from bot.validation.deflated_sharpe import best_by_luck, deflated_sharpe
from bot.validation.significance import Holding, entry_test
from bot.validation.synthetic import synthetic_market
from bot.validation.verdict import judge

TODAY = date(2026, 1, 1)


def rng(seed=0):
    return np.random.default_rng(seed)


# --- Entry timing


def prices(seed, bars=3000, jumps=()):
    """Two random walks; each bar in `jumps` starts a 10-bar rise."""
    moves = rng(seed).normal(0, 0.01, (bars, 2))
    for bar in jumps:
        moves[bar + 1 : bar + 11] += 0.01
    return pd.DataFrame(100 * np.exp(moves.cumsum(axis=0)))


def test_entry_test_finds_planted_skill():
    entries = range(100, 2900, 70)
    holdings = [Holding(i % 2, bar, bar + 10) for i, bar in enumerate(entries)]
    result = entry_test(prices(0, jumps=entries), holdings, np.arange(3000), 1000, rng())
    assert result["p_value"] < 0.01 and len(result["random"]) == 1000


def test_entry_test_is_rarely_fooled_by_random_entries():
    """With no skill, p-values should be spread evenly, so about 5% fall below 0.05."""
    values = []
    for seed in range(300):
        starts = rng(1000 + seed).integers(0, 2900, 40)
        holdings = [Holding(i % 2, int(bar), int(bar) + 10) for i, bar in enumerate(starts)]
        values.append(entry_test(prices(seed), holdings, np.arange(3000), 200, rng(seed))["p_value"])
    assert 0.01 < np.mean(np.array(values) < 0.05) < 0.10
    assert 0.42 < np.mean(values) < 0.58


def test_entry_test_within_one_regime():
    holdings = [Holding(0, bar, bar + 5) for bar in range(0, 200, 10)]
    assert entry_test(prices(0), holdings, np.arange(0, 50), 100, rng()) is None  # 5 trades
    assert entry_test(prices(0), holdings, np.arange(0, 150), 100, rng())["trades"] == 15


# --- Synthetic prices


def bounds(market, timeframe="4h"):
    index = market[timeframe]["BTC"].index
    return index[100], index[-1] + (index[1] - index[0])


def test_shuffled_prices_keep_moves_but_lose_patterns():
    market = make_market(3000)
    # Give every coin strong momentum: each move partly repeats the one before.
    for i, bars in enumerate(market["4h"].values()):
        noise, moves = rng(i).normal(0, 0.01, 3000), np.zeros(3000)
        for t in range(1, 3000):
            moves[t] = 0.6 * moves[t - 1] + noise[t]
        bars["close"] = 100 * np.exp(moves.cumsum())
        bars["open"] = np.r_[100, bars["close"].to_numpy()[:-1]]
        bars["high"] = bars[["open", "close"]].max(axis=1) * 1.001
        bars["low"] = bars[["open", "close"]].min(axis=1) * 0.999

    memory = lambda m: np.log(m["4h"]["BTC"]["close"]).diff().autocorr()
    spread = lambda m: np.log(m["4h"]["BTC"]["close"]).diff().std()
    shuffled = synthetic_market(market, "4h", *bounds(market), 1, rng())
    blocks = synthetic_market(market, "4h", *bounds(market), 120, rng())
    assert memory(market) > 0.5 and memory(blocks) > 0.5
    assert abs(memory(shuffled)) < 0.1
    assert spread(shuffled) == pytest.approx(spread(market), rel=0.1)


def test_synthetic_bars_are_valid_and_coins_move_together():
    market = make_market(2000)
    market["4h"]["ETH"] = market["4h"]["BTC"] * 2  # identical moves
    result = synthetic_market(market, "4h", *bounds(market), 30, rng())["4h"]
    for bars in result.values():
        assert (bars["high"] >= bars[["open", "close"]].max(axis=1) * (1 - 1e-12)).all()
        assert (bars["low"] <= bars[["open", "close"]].min(axis=1) * (1 + 1e-12)).all()
    pd.testing.assert_series_equal(result["BTC"]["close"], result["ETH"]["close"])


def test_synthetic_daily_bars_match_their_hourly_ones():
    market = make_market(24 * 60, timeframe="1h") | make_market(60, ("BTC",), "1d")
    result = synthetic_market(market, "1h", *bounds(market, "1h"), 24, rng())
    hourly, daily = result["1h"]["BTC"], result["1d"]["BTC"]
    assert daily["close"].iloc[5] == hourly["close"].iloc[24 * 6 - 1]
    assert daily["high"].iloc[5] == hourly["high"].iloc[24 * 5 : 24 * 6].max()


# --- Monte Carlo, deflated Sharpe, jitter


def test_resampled_trades():
    result = monte_carlo.resample_trades(np.array([0.1, -0.1]), 4000, rng())
    assert set(np.round(result["final"], 4)) == {0.21, -0.01, -0.19}
    assert set(np.round(result["drawdown"], 4)) == {0.0, -0.1, -0.19}


def test_expected_range_widens_and_is_ordered():
    bands = monte_carlo.expected_range(rng().normal(0.001, 0.03, 900), 365, 20, 500, rng())
    assert len(bands["return_p5"]) == 365
    width = np.array(bands["return_p95"]) - np.array(bands["return_p5"])
    assert width[-1] > 3 * width[5] > 0
    assert (np.diff(bands["drawdown_p95"]) <= 0).all() and bands["drawdown_p95"][-1] < -0.2


def test_deflated_sharpe_punishes_many_trials():
    returns = rng(3).normal(0.0015, 0.02, 1095)
    once = deflated_sharpe(returns, [1.4])
    many = deflated_sharpe(returns, list(rng().normal(0, 0.8, 100)))
    assert once["luck_sharpe"] == 0 and once["probability"] > 0.95
    assert many["probability"] < once["probability"] - 0.2


def test_best_by_luck_matches_simulation():
    simulated = rng().normal(0, 1, (20000, 50)).max(axis=1).mean()
    assert best_by_luck(50, 1.0) == pytest.approx(simulated, rel=0.03)


def test_jitter_respects_whole_numbers():
    params = {"days": 20, "mult": 2.0, "small": 1, "off": 0.0, "rule": "either"}
    single = jitter.one_at_a_time(params, [0.15, 0.25])
    assert {c["days"] for k, _, c in single if k == "days"} == {15, 17, 23, 25}
    assert {k for k, _, _ in single} == {"days", "mult"}  # 1 rounds back to 1, 0 stays 0
    assert all(isinstance(p["days"], int) for p in jitter.all_at_once(params, 0.25, 20, rng()))


# --- Market regimes


def test_regime_uses_only_earlier_days():
    days = pd.date_range("2020-01-01", periods=600, tz="UTC")
    close = pd.Series(np.r_[np.linspace(100, 200, 400), np.linspace(199, 40, 200)], index=days)
    labels = regime.classify(close)
    assert labels.iloc[:219].isna().all()
    assert labels.iloc[300] == "bull" and labels.iloc[-1] == "bear"
    assert "choppy" in set(labels.iloc[400:])
    crash = close.copy()
    crash.iloc[300] = 1.0
    assert regime.classify(crash).iloc[300] == "bull"  # that day's close isn't known yet
    assert regime.classify(crash).iloc[301] != "bull"


# --- Verdict


def good_evidence():
    stats = {"total_return": 1.0, "sharpe": 1.5, "max_drawdown": -0.2}
    held = {"total_return": 0.5, "sharpe": 0.6, "max_drawdown": -0.7}
    regimes = {"bull": {"return": 0.8}, "bear": {"return": 0.1}}
    return {
        "metrics": {"without_stop": stats, "with_stop": stats, "btc_hold": held, "equal_weight": held},
        "entry": {"all": {"p_value": 0.01}}, "permutation": {"p_value": 0.01}, "regimes": regimes,
        "jitter": {"median": 1.4}, "deflated": {"probability": 0.97, "trials": 5}, "halted": None,
        "synthetic": {"percentile": 60.0},
        "early": {"metrics": stats, "equal_weight": held, "period": ["2019-01-01", "2020-12-31"]},
        "holdout": {"metrics": stats, "equal_weight": held, "regimes": regimes},
    }


@pytest.mark.parametrize(
    ("path", "value", "verdict"),
    [
        ((), None, "PAPER-TRADE"),
        (("synthetic", "percentile"), 90.0, "PAPER-TRADE"),  # only a warning
        (("holdout",), None, "NEEDS WORK"),
        (("early",), None, "NEEDS WORK"),
        (("early", "metrics", "sharpe"), 0.5, "NEEDS WORK"),
        (("entry", "all", "p_value"), 0.10, "NEEDS WORK"),
        (("entry", "all"), None, "NEEDS WORK"),  # too few trades to tell
        (("permutation", "p_value"), 0.10, "NEEDS WORK"),
        (("regimes", "bear", "return"), -0.5, "NEEDS WORK"),  # only earns in bull markets
        (("jitter", "median"), 0.5, "NEEDS WORK"),
        (("deflated", "probability"), 0.8, "NEEDS WORK"),
        (("halted",), "drawdown", "NEEDS WORK"),
        (("metrics", "btc_hold", "sharpe"), 2.0, "NEEDS WORK"),
        (("holdout", "metrics", "sharpe"), 0.5, "NEEDS WORK"),
        (("metrics", "without_stop", "total_return"), -0.1, "REJECT"),
        (("holdout", "metrics", "total_return"), -0.1, "REJECT"),
    ],
)
def test_verdict_rules(root, path, value, verdict):
    evidence = json.loads(json.dumps(good_evidence()))
    if path:
        target = evidence
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    assert judge(evidence, load_config().validation["thresholds"])["verdict"] == verdict


def test_no_evidence_of_skill_is_rejected(root):
    evidence = good_evidence()
    evidence["entry"]["all"]["p_value"] = evidence["permutation"]["p_value"] = 0.4
    assert judge(evidence, load_config().validation["thresholds"])["verdict"] == "REJECT"


# --- The whole suite, small


@pytest.fixture
def project(root, edit):
    """Random daily history from mid-2020 to mid-2025 and a quick validation setup."""
    edit("validation.yaml", "synthetic_paths: 500", "synthetic_paths: 12")
    edit("validation.yaml", "permutation_runs: 500", "permutation_runs: 12")
    edit("validation.yaml", "jitter_joint_runs: 100", "jitter_joint_runs: 6")
    coins = load_config().universe.coins
    for coin, bars in make_market(1800, coins, "1d", volatility=0.04)["1d"].items():
        path = history.cache_path(root, "binance", coin, "USDT", "1d")
        path.parent.mkdir(parents=True, exist_ok=True)
        bars.index = pd.date_range("2020-06-01", periods=1800, tz="UTC", name="open_time")
        bars.to_parquet(path)
    (root / "research").mkdir()
    (root / "research" / "EXPERIMENTS.md").write_text("# Log\n\n|---|\n\n## Holdout evaluations\n\n|---|\n")
    return root


def test_validation_end_to_end(project, capsys, edit):
    command = ["validate", "--strategy", "rotation_1d"]
    assert main([*command, "--holdout"]) == 1  # in-sample validation comes first
    assert main(command) == 0
    out = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert out["verdict"] in ("REJECT", "NEEDS WORK") and not out["holdout_used"]
    page = (project / out["report"]).read_text()
    assert "Not tested yet" in page and "How to read this" in page
    assert len(read_experiments(project)) == 2

    assert main([*command, "--holdout"]) == 0
    assert "Tested once" in (project / out["report"]).read_text()
    assert main([*command, "--holdout"]) == 1  # a second look is refused
    assert "already used" in capsys.readouterr().out.splitlines()[-1]

    # Changing settings afterwards needs a new version, which has no holdout yet.
    edit("strategies/rotation_1d.yaml", "momentum_days: 45", "momentum_days: 50")
    assert main(command) == 1
    edit("strategies/rotation_1d.yaml", "version: v2", "version: v3")
    assert main(command) == 0
    assert not json.loads(capsys.readouterr().out.splitlines()[-1])["holdout_used"]


def test_in_sample_validation_never_uses_holdout_prices(project):
    config = load_config()
    before = suite.validate(config, project, "rotation_1d", TODAY)
    for coin in config.universe.coins:
        path = history.cache_path(project, "binance", coin, "USDT", "1d")
        bars = pd.read_parquet(path)
        bars.loc["2024-01-01":] *= 7
        bars.to_parquet(path)
    assert suite.validate(config, project, "rotation_1d", TODAY) == before


def test_settings_typos_are_caught(root, edit):
    edit("validation.yaml", "seed: 42", "sed: 42")
    with pytest.raises(ConfigError, match="sed"):
        suite.Settings.load(load_config())


def test_early_period_is_used_once_and_judged(project, capsys):
    """Random prices stand in for the real early years, stored where they would be cached."""
    config = load_config()
    coins = config.validation["early"]["coins"]
    for coin, bars in make_market(1249, coins, "1d", seed=5, volatility=0.04)["1d"].items():
        path = history.cache_path(project, "binance_early", coin, "USDT", "1d")
        path.parent.mkdir(parents=True, exist_ok=True)
        bars.index = pd.date_range("2017-08-01", periods=1249, tz="UTC", name="open_time")
        bars.to_parquet(path)
    command = ["validate", "--strategy", "tsmom_1d"]
    assert main(command) == 0
    assert main([*command, "--early"]) == 0
    out = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert "in 2019-2020" in out["checks"]["Did it also work in an earlier period it has never seen?"]
    evidence = json.loads((project / "reports" / "tsmom_1d_v1.json").read_text())
    assert evidence["early"]["period"] == ["2019-01-01", "2020-12-31"]
    assert evidence["early"]["coins"] == coins and evidence["early"]["metrics"]["trades"] > 5
    assert len(evidence["early"]["curves"]["dates"]) == 732  # 731 days plus the starting value
    assert "An earlier unseen period" in (project / out["report"]).read_text()
    assert main([*command, "--early"]) == 1
    assert main([*command, "--holdout"]) == 0  # the other period is still available


def test_synthetic_prices_keep_volume_with_its_bar():
    market = make_market(400, timeframe="1d")
    rng = np.random.default_rng(0)
    for bars in market["1d"].values():
        # Busy days are exactly the days with big moves.
        bars["volume"] = 1 + 50 * bars["close"].pct_change().abs().fillna(0)
    index = market["1d"]["BTC"].index
    built = synthetic_market(market, "1d", index[100], index[-1], 1, rng)["1d"]["BTC"]
    moves = built["close"].pct_change().abs()
    assert built["volume"].std() > 0.1
    assert built["volume"].corr(moves) > 0.8
