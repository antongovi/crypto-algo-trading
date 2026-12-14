"""Run every validation test on one strategy and save the evidence.

Everything here uses the in-sample period, except `evaluate_holdout`, which may run once per
frozen strategy version.

The statistical tests run without the drawdown stop: they ask whether the signals are any good,
and a stop that ends trading early would hide the answer. Results with the stop are shown too.
"""

from __future__ import annotations

import dataclasses
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bot.config import Config, ConfigError
from bot.data import BAR_LENGTH
from bot.data.history import load_early, load_history
from bot.engine.backtest import Backtest, load_market, run_backtest
from bot.reporting import regime
from bot.reporting.experiments import log_experiment, log_holdout, read_experiments
from bot.reporting.metrics import daily_nav, drawdown, sharpe, worst_drawdowns
from bot.strategies.base import Market, Strategy
from bot.strategies.registry import create
from bot.validation import jitter, monte_carlo
from bot.validation.deflated_sharpe import deflated_sharpe
from bot.validation.significance import Holding, entry_test
from bot.validation.synthetic import synthetic_market
from bot.validation.verdict import judge

HOLDOUT_LEDGER = Path("research") / "holdout.json"
HORIZON_DAYS = 365
LATE, EARLY = "", " early"  # ledger key endings
BENCHMARKS = ("btc_hold", "equal_weight")


@dataclass(frozen=True)
class Settings:
    """config/validation.yaml"""

    in_sample: dict[str, date]
    holdout: dict[str, date | None]
    early: dict[str, Any]
    seed: int
    significance_random_sets: int
    trade_bootstrap_runs: int
    synthetic_paths: int
    synthetic_block_days: int
    permutation_runs: int
    jitter_steps: list[float]
    jitter_joint_runs: int
    band_runs: int
    thresholds: dict[str, float]

    @classmethod
    def load(cls, config: Config) -> Settings:
        try:
            return cls(**config.validation)
        except TypeError as exc:
            raise ConfigError(f"validation.yaml: {exc}") from exc


def evidence_path(root: Path, name: str, version: str) -> Path:
    return root / "reports" / f"{name}_{version}.json"


def validate(config: Config, root: Path, name: str, today: date) -> dict[str, Any]:
    """Run the in-sample tests, judge them, and save reports/<strategy>_<version>.json."""
    settings = Settings.load(config)
    strategy, version = create(config, name), config.strategies[name].version
    holdout = _past_holdout(config, root, name)
    early = _past_holdout(config, root, name, EARLY)
    start, end = settings.in_sample["start"], settings.in_sample["end"]
    market = _until(load_market(config, root, strategy), end)

    with_stop = run_backtest(config, name, market, start, end)
    run = run_backtest(config, name, market, start, end, breaker=False)
    for result, stop in ((with_stop, True), (run, False)):
        log_experiment(
            root, name, version, strategy.params, f"{start} to {end}", config.costs.profile,
            stop, result.metrics, today, "validated",
        )
    benchmarks = _benchmarks(config, root, start, end)
    nav = daily_nav(run.journal.curve)
    returns = nav.pct_change().dropna()
    regimes = regime.classify(load_history(config, root, "BTC", "1d")["close"])
    rng = np.random.default_rng(settings.seed)

    evidence: dict[str, Any] = {
        "strategy": name,
        "version": version,
        "created": today.isoformat(),
        "frozen": frozen_settings(config, name),
        "costs": dataclasses.asdict(config.costs),
        "period": [start.isoformat(), end.isoformat()],
        "coins": list(strategy.coins),
        "metrics": {
            "without_stop": run.metrics,
            "with_stop": with_stop.metrics,
            **{benchmark: b.metrics for benchmark, b in benchmarks.items()},
        },
        "halted": with_stop.engine.risk.halted,
        "curves": _curves({"without_stop": run, "with_stop": with_stop, **benchmarks}),
        "worst_drawdowns": _readable(worst_drawdowns(nav)),
        "regimes": by_regime(returns, regimes),
        "profit": _profit_sources(run),
        "entry": _entry_tests(run, market, strategy, regimes, settings, rng),
        "trade_order": _trade_order(run, settings, rng),
        "expected_range": monte_carlo.expected_range(
            returns.to_numpy(), HORIZON_DAYS, settings.synthetic_block_days, settings.band_runs, rng
        ),
        "holdout": holdout,
        "early": early,
    }
    with _Runner(config, name, market, start, end) as runner:
        evidence |= _price_tests(runner, strategy, settings, run.metrics["sharpe"] or 0.0)
        evidence["jitter"] = _jitter(runner, strategy, settings, rng)
    evidence["deflated"] = deflated_sharpe(returns.to_numpy(), _trial_sharpes(root))
    evidence |= judge(evidence, settings.thresholds)
    _save(evidence_path(root, name, version), evidence)
    return evidence


def evaluate_holdout(config: Config, root: Path, name: str, today: date) -> dict[str, Any]:
    """Look at the holdout (2024 onwards), once, then update the verdict."""
    settings = Settings.load(config)
    evidence = _frozen_evidence(config, root, name, LATE)
    start = settings.holdout["start"]
    market = load_market(config, root, create(config, name))
    # Stop at the last day for which every needed bar exists.
    last = min(b.index[-1] + BAR_LENGTH[tf] for tf, c in market.items() for b in c.values())
    end = settings.holdout["end"] or (last - pd.Timedelta(days=1)).date()
    benchmarks = _benchmarks(config, root, start, end)
    btc = load_history(config, root, "BTC", "1d")["close"]
    return _look_once(config, root, name, evidence, LATE, market, benchmarks, btc, start, end, today)


def evaluate_early(config: Config, root: Path, name: str, today: date) -> dict[str, Any]:
    """Look at the years before the in-sample period, once, then update the verdict."""
    period = Settings.load(config).early
    evidence = _frozen_evidence(config, root, name, EARLY)
    start, end = period["start"], period["end"]
    older = dataclasses.replace(
        config, universe=dataclasses.replace(config.universe, coins=tuple(period["coins"]))
    )

    def load(strategy_name: str) -> Market:
        return {
            tf: {c: load_early(config, root, c, tf, period["data_from"], end) for c in coins}
            for tf, coins in create(older, strategy_name).data_needs().items()
        }

    benchmarks = {b: run_backtest(older, b, load(b), start, end) for b in BENCHMARKS}
    btc = load("btc_hold")["1d"]["BTC"]["close"]
    return _look_once(
        older, root, name, evidence, EARLY, load(name), benchmarks, btc, start, end, today
    )


def _frozen_evidence(config: Config, root: Path, name: str, which: str) -> dict[str, Any]:
    """The in-sample evidence, provided this version may still look at the unseen period."""
    version = config.strategies[name].version
    path = evidence_path(root, name, version)
    if not path.is_file():
        raise ConfigError(f"run `validate --strategy {name}` before looking at unseen data")
    evidence = json.loads(path.read_text())
    if evidence["frozen"] != frozen_settings(config, name):
        raise ConfigError("settings changed since the in-sample validation; run it again first")
    if _past_holdout(config, root, name, which):
        raise ConfigError(f"this unseen period was already used for {name} {version}")
    return evidence


def _look_once(
    config: Config, root: Path, name: str, evidence: dict[str, Any], which: str, market: Market,
    benchmarks: dict[str, Backtest], btc: pd.Series, start: date, end: date, today: date,
) -> dict[str, Any]:
    """Run on an unseen period, record that it was used, and judge again."""
    version = config.strategies[name].version
    run = run_backtest(config, name, market, start, end, breaker=False)
    with_stop = run_backtest(config, name, market, start, end)
    regimes = regime.classify(btc)
    result = {
        "evaluated": today.isoformat(),
        "frozen": evidence["frozen"],
        "coins": list(config.universe.coins),
        "period": [start.isoformat(), end.isoformat()],
        "metrics": run.metrics,
        "with_stop": with_stop.metrics,
        "halted": with_stop.engine.risk.halted,
        **{benchmark: b.metrics for benchmark, b in benchmarks.items()},
        "curves": _curves({"without_stop": run, "with_stop": with_stop, **benchmarks}),
        "regimes": by_regime(daily_nav(run.journal.curve).pct_change().dropna(), regimes),
    }
    ledger = _ledger(root)
    _save(root / HOLDOUT_LEDGER, ledger | {f"{name} {version}{which}": result})
    log_holdout(root, name, version, f"{start} to {end}", run.metrics, today)
    evidence["early" if which == EARLY else "holdout"] = result
    evidence |= judge(evidence, Settings.load(config).thresholds)
    _save(evidence_path(root, name, version), evidence)
    return evidence


def frozen_settings(config: Config, name: str) -> dict[str, Any]:
    """Everything that must stay the same between in-sample validation and the holdout."""
    settings = config.strategies[name]
    return {
        "timeframe": settings.timeframe,
        "params": dict(settings.params),
        "max_positions": settings.max_positions,
        "max_exposure": settings.max_exposure,
        "max_drawdown_halt": config.risk.max_drawdown_halt,
        "coins": list(config.universe.coins),
        "taker_fee": config.costs.taker_fee,
        "slippage": config.costs.slippage,
    }


def by_regime(returns: pd.Series, regimes: pd.Series) -> dict[str, dict[str, float]]:
    """Performance on the days of each market regime."""
    labels = regimes.reindex(returns.index)
    return {
        name: {
            "days": len(part),
            "return": float((1 + part).prod() - 1),
            "sharpe": sharpe(part),
        }
        for name in regime.REGIMES
        if len(part := returns[labels == name])
    }


# --- The individual tests


def _entry_tests(
    run: Backtest, market: Market, strategy: Strategy, regimes: pd.Series, settings: Settings,
    rng: np.random.Generator,
) -> dict[str, Any]:
    curve = run.journal.curve
    step = BAR_LENGTH[strategy.timeframe]
    frames = market[strategy.timeframe]
    opens = pd.DataFrame({coin: frames[coin]["open"] for coin in strategy.coins})
    opens = opens.reindex(curve.index - step)
    at = opens.index.get_loc
    column = {coin: i for i, coin in enumerate(strategy.coins)}
    holdings = [
        Holding(column[t.coin], at(t.entry_time), at(t.exit_time)) for t in run.journal.trades
    ] + [
        Holding(column[p.coin], at(p.entry_time), len(opens) - 1)
        for p in run.engine.portfolio.positions.values()
    ]
    labels = regimes.reindex(opens.index.floor("1D")).to_numpy()
    groups = {"all": np.arange(len(opens))}
    groups |= {name: np.flatnonzero(labels == name) for name in regime.REGIMES}
    results = {}
    for group, eligible in groups.items():
        result = entry_test(opens, holdings, eligible, settings.significance_random_sets, rng)
        if result:
            result["random"] = _histogram(result["random"])
        results[group] = result
    return results


def _trade_order(run: Backtest, settings: Settings, rng: np.random.Generator) -> dict[str, Any] | None:
    returns = _trade_returns(run)
    if len(returns) < 2:
        return None
    result = monte_carlo.resample_trades(returns, settings.trade_bootstrap_runs, rng)
    return {
        name: {
            "percentiles": _percentiles(values),
            "histogram": _histogram(values),
        }
        for name, values in result.items()
    } | {"actual": {"final": run.metrics["total_return"], "drawdown": run.metrics["max_drawdown"]}}


def _price_tests(
    runner: _Runner, strategy: Strategy, settings: Settings, actual: float
) -> dict[str, Any]:
    per_day = int(pd.Timedelta(days=1) / BAR_LENGTH[strategy.timeframe])
    block = settings.synthetic_block_days * per_day
    paths = runner.run([("prices", block, settings.seed + i) for i in range(settings.synthetic_paths)])
    shuffled = runner.run([("prices", 1, settings.seed + i) for i in range(settings.permutation_runs)])
    return {
        "synthetic": {
            "block_days": settings.synthetic_block_days,
            "actual": actual,
            "percentile": float(100 * (paths < actual).mean()),
            "losing": float((paths < 0).mean()),
            "percentiles": _percentiles(paths),
            "histogram": _histogram(paths),
        },
        "permutation": {
            "actual": actual,
            "p_value": float((1 + (shuffled >= actual).sum()) / (1 + len(shuffled))),
            "percentiles": _percentiles(shuffled),
            "histogram": _histogram(shuffled),
        },
    }


def _jitter(
    runner: _Runner, strategy: Strategy, settings: Settings, rng: np.random.Generator
) -> dict[str, Any]:
    params, steps = strategy.params, settings.jitter_steps
    single = jitter.one_at_a_time(params, steps)
    joint = jitter.all_at_once(params, max(steps), settings.jitter_joint_runs, rng)
    first, second = jitter.grid(params, strategy.KEY_PARAMS, steps)
    cells = [dict(zip(strategy.KEY_PARAMS, (a, b))) for b in second for a in first]
    results = runner.run([("params", p) for p in [*(s[2] for s in single), *joint, *cells]])
    one, together, heat = np.split(results, [len(single), len(single) + len(joint)])
    return {
        "median": float(np.median(together)),
        "percentiles": _percentiles(together),
        "single": [
            {"param": k, "change": round(f - 1, 4), "value": p[k], "sharpe": round(float(s), 3)}
            for (k, f, p), s in zip(single, one)
        ],
        "heatmap": {
            "x_name": strategy.KEY_PARAMS[0], "y_name": strategy.KEY_PARAMS[1],
            "x": first, "y": second,
            "sharpe": np.round(heat.reshape(len(second), len(first)), 3).tolist(),
        },
    }


def _trial_sharpes(root: Path) -> list[float]:
    """One Sharpe for every different parameter set ever logged, over all strategies."""
    latest = {}
    for row in read_experiments(root):
        if row["breaker"] == "off" and row["sharpe"] != "n/a":
            latest[row["strategy"], row["params"]] = float(row["sharpe"])
        else:
            latest.setdefault((row["strategy"], row["params"]), 0.0)
    return list(latest.values())


# --- Running many backtests in parallel

_shared: dict[str, Any] = {}


def _set_shared(*args: Any) -> None:
    _shared["args"] = args


def _sharpe_of(task: tuple) -> float:
    """Sharpe of one variation; 0 if it never traded."""
    config, name, market, start, end = _shared["args"]
    params = None
    if task[0] == "prices":
        _, block, seed = task
        after = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
        market = synthetic_market(
            market, config.strategies[name].timeframe, pd.Timestamp(start, tz="UTC"), after, block,
            np.random.default_rng(seed),
        )
    else:
        params = task[1]
    return run_backtest(config, name, market, start, end, params, breaker=False).metrics["sharpe"] or 0.0


class _Runner:
    """A pool of processes that each hold the market data."""

    def __init__(self, *shared: Any) -> None:
        self.pool = ProcessPoolExecutor(os.cpu_count(), initializer=_set_shared, initargs=shared)

    def __enter__(self) -> _Runner:
        return self

    def __exit__(self, *_: Any) -> None:
        self.pool.shutdown(cancel_futures=True)

    def run(self, tasks: list[tuple]) -> np.ndarray:
        return np.array(list(self.pool.map(_sharpe_of, tasks, chunksize=4)))


# --- Helpers


def _until(market: Market, end: date) -> Market:
    """Cut off the holdout, so that no in-sample test can see it."""
    after = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    return {tf: {c: b[b.index < after] for c, b in coins.items()} for tf, coins in market.items()}


def _benchmarks(config: Config, root: Path, start: date, end: date) -> dict[str, Backtest]:
    return {
        name: run_backtest(
            config, name, load_market(config, root, create(config, name)), start, end
        )
        for name in BENCHMARKS
    }


def _trade_returns(run: Backtest) -> np.ndarray:
    """Each trade's profit as a fraction of the account when it opened, open ones included."""
    curve = run.journal.curve["equity"]
    opened = lambda time: curve.asof(time) if time >= curve.index[0] else curve.iloc[0]
    portfolio = run.engine.portfolio
    results = [(t.entry_time, t.pnl) for t in run.journal.trades]
    results += [
        (p.entry_time, p.sold_value + portfolio.position_value(c) - p.bought_value - p.fees)
        for c, p in portfolio.positions.items()
    ]
    return np.array([pnl / opened(time) for time, pnl in sorted(results)])


def _profit_sources(run: Backtest) -> dict[str, Any]:
    """Where the profit came from, to spot dependence on one coin or a few trades."""
    portfolio = run.engine.portfolio
    by_coin = dict.fromkeys(run.engine.strategy.coins, 0.0)
    for trade in run.journal.trades:
        by_coin[trade.coin] += trade.pnl
    still_open = 0.0
    for coin, p in portfolio.positions.items():
        value = p.sold_value + portfolio.position_value(coin) - p.bought_value - p.fees
        by_coin[coin] += value
        still_open += value
    closed = sorted((t.pnl for t in run.journal.trades), reverse=True)
    return {
        "by_coin": by_coin,
        "open_positions": still_open,
        "total": sum(closed) + still_open,
        "best_5_trades": sum(closed[:5]),
    }


def _curves(runs: dict[str, Backtest]) -> dict[str, Any]:
    """Daily values for charts."""
    navs = {name: daily_nav(run.journal.curve) for name, run in runs.items()}
    dates = next(iter(navs.values())).index
    return {
        "dates": [d.date().isoformat() for d in dates],
        "nav": {name: nav.round(5).tolist() for name, nav in navs.items()},
        "drawdown": {name: drawdown(nav).round(5).tolist() for name, nav in navs.items()},
    }


def _percentiles(values: np.ndarray) -> dict[str, float]:
    return {f"p{p}": float(np.percentile(values, p)) for p in monte_carlo.PERCENTILES}


def _histogram(values: np.ndarray, bins: int = 40) -> dict[str, list[float]]:
    """Bar counts between the 0.5th and 99.5th percentile; stragglers go in the end bars."""
    low, high = np.percentile(values, [0.5, 99.5])
    if high - low < 1e-9:
        low, high = low - 0.5, high + 0.5
    counts, edges = np.histogram(np.clip(values, low, high), bins=bins, range=(low, high))
    return {"edges": np.round(edges, 6).tolist(), "counts": counts.tolist()}


def _readable(drawdowns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    day = lambda value: value.date().isoformat() if isinstance(value, pd.Timestamp) else value
    return [{key: day(value) for key, value in item.items()} for item in drawdowns]


def _ledger(root: Path) -> dict[str, Any]:
    path = root / HOLDOUT_LEDGER
    return json.loads(path.read_text()) if path.is_file() else {}


def _past_holdout(
    config: Config, root: Path, name: str, which: str = LATE
) -> dict[str, Any] | None:
    """This version's result on an unseen period, if it was already used."""
    version = config.strategies[name].version
    past = _ledger(root).get(f"{name} {version}{which}")
    if past and past["frozen"] != frozen_settings(config, name):
        raise ConfigError(
            f"{name} {version} changed after its holdout was used; give it a new version"
        )
    return past


def _save(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(content, indent=1, allow_nan=False))
