"""The wording of Telegram messages."""

from __future__ import annotations

from typing import Any

import pandas as pd

from bot.reporting.metrics import drawdown
from bot.reporting.page import LABELS, money, percent
from bot.runtime.account import PaperAccount


def price(value: float) -> str:
    """Prices from fractions of a cent (DOGE) to tens of thousands (BTC)."""
    return f"${value:,.2f}" if value >= 10 else f"${value:.4f}"


def trades(name: str, fills: list[dict[str, Any]], closed: list[dict[str, Any]], zone: str) -> list[str]:
    """One message per fill."""
    results = {(t["coin"], t["exit_time"]): t for t in closed}
    messages = []
    for fill in fills:
        buy = fill["side"] == "buy"
        when = pd.Timestamp(fill["time"]).tz_convert(zone)
        lines = [
            f"{'🟢 Bought' if buy else '🔴 Sold'} {fill['coin']} (paper) · {LABELS[name]}",
            f"{money(fill['quantity'] * fill['price'])} at {price(fill['price'])}, {when:%d %b %H:%M}",
            f"Why: {fill['reason']}",
        ]
        if not buy and (trade := results.get((fill["coin"], fill["time"]))):
            lines.append(f"Result: {money(trade['pnl'])} ({percent(trade['return_pct'], 1, True)})")
        messages.append("\n".join(lines))
    return messages


def alert(name: str, text: str) -> str:
    return f"⚠️ {LABELS[name]}: {text}"


def failure(errors: list[str]) -> str:
    return "🚨 The bot had a problem:\n" + "\n".join(f"• {e}" for e in errors)


def recovered(hours: float) -> str:
    return f"✅ The bot is running again after {hours:.0f} hours without a successful run. Missed bars were caught up."


def gate_change(name: str, gate: dict[str, Any], days: int) -> str:
    if gate["ready"]:
        lines = [f"• {c['name']}: {c['detail']}" for c in gate["checks"]]
        return (
            f"🏁 {LABELS[name]} is READY FOR LIVE after {days} days of paper trading.\n"
            + "\n".join(lines)
            + "\n\nThis is a recommendation. Nothing changes unless you switch it yourself."
        )
    failed = [f"• {c['name']}: {c['detail']}" for c in gate["checks"] if not c["passed"]]
    return f"↩️ {LABELS[name]} is no longer ready for live:\n" + "\n".join(failed)


def daily(
    strategies: list[PaperAccount], baselines: list[PaperAccount], failures: int, now: pd.Timestamp
) -> str:
    """Every morning: money won or lost, trades made and coins held, per strategy."""
    day_ago = now - pd.Timedelta(days=1)
    started = [account for account in strategies if account.history["curve"]]
    results = {a.name: _profit(a.curve, day_ago) for a in started}
    day, total = (sum(result[i] for result in results.values()) for i in (0, 1))
    lines = [
        f"☀️ Good morning · {now:%a %d %b} (paper trading)",
        f"All strategies: {_signed(day)} in the last day, {_signed(total)} since the start",
    ]
    for account in started:
        curve, portfolio, fills = account.curve, account.engine.portfolio, account.history["fills"]
        today, overall = results[account.name]
        mark = "⛔" if account.engine.risk.halted else _mark(today)
        recent = sum(pd.Timestamp(fill["time"]) > day_ago for fill in fills)
        holdings = ", ".join(
            f"{coin} {money(portfolio.position_value(coin))}" for coin in portfolio.positions
        )
        lines += [
            "",
            f"{mark} {LABELS[account.name]}: {money(curve['equity'].iloc[-1])}",
            f"Last day {_signed(today)} ({_change(curve, day_ago)}) · since start "
            f"{_signed(overall)} ({percent(curve['nav'].iloc[-1] - 1, 1, True)})",
            f"Trades: {recent} in the last day, {len(fills)} in total · "
            f"fees so far {money(sum(fill['fee'] for fill in fills))}",
            f"Holds {holdings or 'only cash'}",
        ]
    lines += ["", "For comparison"]
    for account in baselines:
        curve = account.curve
        if not curve.empty:
            today, overall = _profit(curve, day_ago)
            lines.append(
                f"{LABELS[account.name]}: last day {_signed(today)} · since start {_signed(overall)}"
            )
    if failures:
        lines += ["", f"⚠️ Failed runs in the last day: {failures}"]
    return "\n".join(lines)


def _profit(curve: pd.DataFrame, since: pd.Timestamp) -> tuple[float, float]:
    """Dollars made since `since` and since the start. Deposits don't count as profit."""
    profit = curve["equity"] - curve["contributed"]
    before = profit[profit.index <= since]
    total = float(profit.iloc[-1])
    return total - (float(before.iloc[-1]) if len(before) else 0.0), total


def _signed(value: float) -> str:
    value = round(value, 2)
    return f"+{money(value)}" if value > 0 else money(abs(value) if value == 0 else value)


def _mark(value: float) -> str:
    value = round(value, 2)
    return "🟢" if value > 0 else "🔴" if value < 0 else "⚪"


def weekly(
    strategies: list[PaperAccount], baselines: list[PaperAccount], gates: dict[str, Any],
    now: pd.Timestamp,
) -> str:
    """Last seven days and since the start, strategies first."""
    week_ago = now - pd.Timedelta(days=7)
    lines = ["📊 Weekly summary (paper trading)"]
    for account in strategies:
        curve = account.curve
        if curve.empty:
            continue
        recent = [t for t in account.history["trades"] if pd.Timestamp(t["exit_time"]) > week_ago]
        passed = sum(c["passed"] for c in gates[account.name]["checks"])
        halted = account.engine.risk.halted
        lines += [
            "",
            LABELS[account.name] + (" ⛔ halted" if halted else ""),
            f"Week {_change(curve, week_ago)} · since start {percent(curve['nav'].iloc[-1] - 1, 1, True)}"
            f" · worst drop {percent(drawdown(curve['nav']).min(), 1)}",
            f"{len(recent)} trades finished · go-live gate {passed}/{len(gates[account.name]['checks'])}",
        ]
    lines += ["", "For comparison"]
    for account in baselines:
        curve = account.curve
        if not curve.empty:
            lines.append(
                f"{LABELS[account.name]}: week {_change(curve, week_ago)} · since start "
                f"{percent(curve['nav'].iloc[-1] - 1, 1, True)}"
            )
    return "\n".join(lines)


def _change(curve: pd.DataFrame, since: pd.Timestamp) -> str:
    before = curve["nav"][curve.index <= since]
    start = before.iloc[-1] if len(before) else 1.0
    return percent(curve["nav"].iloc[-1] / start - 1, 1, True)
