"""The promotion gate: has a paper strategy earned the right to trade real money?

Passing is a recommendation. Only Anton can switch a strategy to live.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from bot.config import Config
from bot.reporting.metrics import daily_nav, drawdown, sharpe
from bot.reporting.page import money
from bot.runtime.account import PaperAccount, real_cost
from bot.validation.suite import evidence_path, frozen_settings


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    detail: str


def evaluate(
    config: Config, root: Path, account: PaperAccount, btc: PaperAccount, health: dict[str, Any],
    now: pd.Timestamp,
) -> dict[str, Any]:
    """Every gate condition for one strategy. Anything that can't be judged yet doesn't pass."""
    gate = config.promotion_gate
    need, perform, reliable = gate["minimum_evidence"], gate["performance"], gate["reliability"]
    path = evidence_path(root, account.name, account.version)
    evidence = json.loads(path.read_text()) if path.is_file() else None
    verdict = evidence["verdict"] if evidence else "not validated"
    if evidence and evidence["frozen"] != frozen_settings(config, account.name):
        verdict = "validated with other settings"

    curve = account.curve
    days = account.days
    trades = len(account.history["trades"])
    wanted = need["min_closed_trades"][account.name]
    checks = [
        GateCheck("Validation verdict", verdict == need["required_verdict"],
                  f"{verdict} (needs {need['required_verdict']})"),
        GateCheck("Days of paper trading", days >= need["min_paper_days"],
                  f"{days}/{need['min_paper_days']} days"),
        GateCheck("Finished trades", trades >= wanted, f"{trades}/{wanted} trades"),
    ]
    missed = account.missing_bars() - health["explained_gaps"]
    checks += _performance(curve, days, evidence, btc, account, perform)
    checks += [
        GateCheck(
            "Real costs close to the model", *_costs(account, perform["max_cost_ratio_vs_model"])
        ),
        GateCheck(
            "Replay matches paper trading",
            days >= 1 and health["replay_differences"] <= reliable["max_replay_discrepancies"],
            f"{health['replay_differences']} differences" if days >= 1 else "no data yet",
        ),
        GateCheck("No unexplained failures", *_failures(health, days, reliable, now)),
        GateCheck(
            "No missed bars", days >= 1 and missed <= reliable["max_missed_bars"],
            f"{missed} missed" if days >= 1 else "no data yet",
        ),
    ]
    # Plain booleans: numpy's can't be saved as JSON.
    results = [asdict(check) | {"passed": bool(check.passed)} for check in checks]
    return {"ready": all(r["passed"] for r in results), "checks": results}


def _performance(
    curve: pd.DataFrame, days: int, evidence: dict | None, btc: PaperAccount,
    account: PaperAccount, limits: dict[str, Any],
) -> list[GateCheck]:
    names = ["Return within the expected range", "Drop no worse than expected",
             "Profit after costs", "Better than holding BTC"]
    if days < 1 or evidence is None:
        return [GateCheck(name, False, "no data yet") for name in names]

    bands = evidence["expected_range"]
    horizon = min(days, len(bands["return_p50"])) - 1
    low, high = (bands[f"return_p{p}"][horizon] for p in limits["return_band_percentiles"])
    worst_expected = bands[f"drawdown_p{limits['max_drawdown_percentile']}"][horizon]
    total = float(curve["nav"].iloc[-1] - 1)
    worst = float(drawdown(curve["nav"]).min())
    profit = float(curve["equity"].iloc[-1] - curve["contributed"].iloc[-1])

    return [
        GateCheck(names[0], low <= total <= high, f"{total:+.1%}, expected {low:+.1%} to {high:+.1%}"),
        GateCheck(names[1], worst >= worst_expected, f"{worst:.1%}, limit {worst_expected:.1%}"),
        GateCheck(names[2], profit >= limits["min_net_pnl_usd"], money(profit)),
        GateCheck(names[3], *_against_btc(curve, btc, account.started, limits)),
    ]


def _against_btc(
    curve: pd.DataFrame, btc: PaperAccount, started: str, limits: dict[str, Any]
) -> tuple[bool, str]:
    held = btc.curve
    held = held[held.index > pd.Timestamp(started)]
    if len(held) < 10 or len(curve) < 10:
        return False, "too early to compare"
    # Rebase, as BTC's account may have started on a different day.
    held = held.assign(nav=held["nav"] / held["nav"].iloc[0])
    ours, theirs = daily_nav(curve), daily_nav(held)
    our_sharpe = sharpe(ours.pct_change().dropna()) or 0.0
    btc_sharpe = sharpe(theirs.pct_change().dropna()) or 0.0
    our_drop, btc_drop = (float(drawdown(c["nav"]).min()) for c in (curve, held))
    similar = ours.iloc[-1] >= theirs.iloc[-1] - limits["similar_return_tolerance"]
    calmer = our_drop >= btc_drop * (1 - limits["drawdown_reduction_alternative"])
    detail = (f"Sharpe {our_sharpe:.2f} against {btc_sharpe:.2f}; "
              f"worst drop {our_drop:.1%} against {btc_drop:.1%}")
    return our_sharpe >= btc_sharpe or (similar and calmer), detail


def _costs(account: PaperAccount, limit: float) -> tuple[bool, str]:
    """Costs at the prices seen when orders were due, against the modelled costs."""
    pairs = [(real_cost(f), f["fee"] + f["slippage"]) for f in account.history["fills"]]
    known = [(real, modelled) for real, modelled in pairs if real is not None]
    if not known:
        return False, "no orders measured yet"
    ratio = sum(r for r, _ in known) / sum(m for _, m in known)
    return ratio <= limit, f"{ratio:.2f}x the model over {len(known)} orders, limit {limit}x"


def _failures(
    health: dict[str, Any], days: int, limits: dict[str, Any], now: pd.Timestamp
) -> tuple[bool, str]:
    window = pd.Timedelta(days=limits["clean_window_days"])
    recent = [f for f in health["failures"] if pd.Timestamp(f["time"]) > now - window]
    if len(recent) > limits["max_unhandled_failures"]:
        return False, f"{len(recent)} in the last {window.days} days"
    running = min(days, window.days)
    return running >= window.days, f"{running}/{window.days} clean days"
