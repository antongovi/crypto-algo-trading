"""Half in ensemble_1d, half in rotation_1d, as two separate accounts (no new settings).

Run from the project folder: .venv/bin/python research/blend.py
Uses the saved validation results, so it takes no new look at the unseen periods.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from bot.config import load_config
from bot.data import stocks
from bot.engine.backtest import load_market, run_backtest
from bot.reporting.experiments import log_experiment
from bot.reporting.metrics import daily_nav, drawdown, sharpe
from bot.strategies.registry import create
from bot.validation.synthetic import synthetic_market

ROOT = Path(".")
PARTS = {"ensemble_1d": "v1", "rotation_1d": "v2"}
START, END = date(2021, 1, 1), date(2023, 12, 31)
RUNS = 500


def scrambled(task: tuple[int, int]) -> list[float]:
    """Sharpe of each part and of the blend on one scrambled history."""
    block, seed = task
    config = load_config()
    after = pd.Timestamp(END, tz="UTC") + pd.Timedelta(days=1)
    market = load_market(config, ROOT, create(config, "rotation_1d"))
    market = {tf: {c: b[b.index < after] for c, b in coins.items()} for tf, coins in market.items()}
    built = synthetic_market(
        market, "1d", pd.Timestamp(START, tz="UTC"), after, block, np.random.default_rng(seed))
    navs = [
        daily_nav(run_backtest(config, name, built, START, END, breaker=False).journal.curve)
        for name in PARTS
    ]
    return [sharpe(n.pct_change().dropna()) or 0.0 for n in (*navs, sum(navs) / 2)]


def describe(nav: pd.Series) -> dict[str, float]:
    years = (len(nav) - 1) / 365.25
    return {
        "total_return": nav.iloc[-1] / nav.iloc[0] - 1, "cagr": (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1,
        "sharpe": sharpe(nav.pct_change().dropna()), "max_drawdown": float(drawdown(nav / nav.iloc[0]).min()),
    }


def main() -> None:
    path = ROOT / "data" / "SPY.csv"
    stocks.update(path, pd.Timestamp.now(tz="UTC"))
    prices = stocks.load(path)
    reports = {n: json.loads((ROOT / "reports" / f"{n}_{v}.json").read_text()) for n, v in PARTS.items()}
    actual = None
    for title, pick in (("2019-20", lambda e: e["early"]), ("2021-23", lambda e: e), ("2024-", lambda e: e["holdout"])):
        navs = {}
        for name, evidence in reports.items():
            curves = pick(evidence)["curves"]
            index = pd.to_datetime(curves["dates"], utc=True)
            navs[name] = pd.Series(curves["nav"]["without_stop"], index=index)
            navs["btc_hold"] = pd.Series(curves["nav"]["btc_hold"], index=index)
        navs["blend"] = (navs["ensemble_1d"] + navs["rotation_1d"]) / 2
        navs["sp500"] = stocks.value_at(prices, index + pd.Timedelta(days=1))
        daily = {n: navs[n].pct_change().dropna() for n in PARTS}
        print(f"\n{title}   correlation of the two: {np.corrcoef(*daily.values())[0, 1]:.2f}")
        for name, nav in navs.items():
            d = describe(nav)
            print(f"  {name:12} {d['total_return']:+7.0%}  yearly {d['cagr']:+6.1%}  sharpe {d['sharpe']:.2f}  worst {d['max_drawdown']:.0%}")
            if title == "2021-23" and name == "blend":
                actual = d["sharpe"]
                log_experiment(
                    ROOT, "blend", "v1", {"ensemble_1d": 0.5, "rotation_1d": 0.5},
                    f"{START} to {END}", load_config().costs.profile, False, d | {"trades": "-"},
                    date.today(), "half in each, from their validated runs")
    if "--quick" in sys.argv:
        return
    with ProcessPoolExecutor() as pool:
        for block, title in ((1, "scrambled prices"), (20, "other versions of history")):
            results = np.array(list(pool.map(scrambled, [(block, 42 + i) for i in range(RUNS)], chunksize=4)))
            blend = results[:, 2]
            print(f"\n{title}: as good as the real {actual:.2f} in {(blend >= actual).mean():.1%} of runs; "
                  f"middle Sharpe ensemble {np.median(results[:, 0]):.2f}, rotation {np.median(results[:, 1]):.2f}, "
                  f"blend {np.median(blend):.2f}; blend lost money-for-risk in {(blend < 0).mean():.1%}")


if __name__ == "__main__":
    main()
