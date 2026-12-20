"""The wording of Telegram messages."""

from __future__ import annotations

from html import escape
from typing import Any

import pandas as pd

from bot.reporting.metrics import drawdown
from bot.reporting.page import LABELS, SHORT, money, percent, price, signed
from bot.runtime.account import PaperAccount
from bot.runtime.benchmark import StockIndex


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


def late(hours: float) -> str:
    return (
        f"⏰ GitHub started the bot {hours:.0f} hours late. Nothing was lost: every price candle "
        "it missed was processed in order, as if it had run on time."
    )


def market_line(btc_close: pd.Series) -> str | None:
    """Where BTC stands against its 200-day average, which both main strategies watch."""
    if len(btc_close) < 200:
        return None
    gap = btc_close.iloc[-1] / btc_close.rolling(200).mean().iloc[-1] - 1
    if gap < 0:
        return (f"🐻 BTC is {percent(-gap)} below its 200-day average. The strategies are "
                "built to wait in cash in markets like this, so few or no trades is normal.")
    return f"🐂 BTC is {percent(gap)} above its 200-day average: the strategies may buy."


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


def summary(
    strategies: list[PaperAccount], baselines: list[PaperAccount], gates: dict[str, Any],
    failures: int, now: pd.Timestamp, weekly: bool = False, stocks: StockIndex | None = None,
    market: str | None = None,
) -> str:
    """The morning message, or the longer one on Mondays, in Telegram's HTML."""
    since = now - pd.Timedelta(days=7 if weekly else 1)
    period = "7 days" if weekly else "24h"
    strategies, baselines = (
        [a for a in accounts if a.history["curve"]] for accounts in (strategies, baselines)
    )
    compared = [*baselines, *([stocks] if stocks else [])]
    profits = {a.name: _profit(a.curve, since) for a in [*strategies, *compared]}
    recent, total = (sum(profits[a.name][i] for a in strategies) for i in (0, 1))
    value = sum(account.curve["equity"].iloc[-1] for account in strategies)
    title = "📅 <b>Your week" if weekly else "☀️ <b>Good morning"
    lines = [
        f"{title} · {now:%a %-d %b}</b>",
        "",
        f"{_direction(recent)} <b>{signed(recent)}</b> in the last {period}",
        f"💰 <b>{money(value)}</b> in total, {signed(total)} since the start",
    ]
    for rival, what in (("btc_hold", "BTC"), ("sp500", "the S&P 500")):
        if rival in profits:
            ahead = sum(profits[a.name][1] > profits[rival][1] for a in strategies)
            lines.append(f"🏁 {ahead} of {len(strategies)} strategies ahead of {escape(what)}")

    def row(account: PaperAccount | StockIndex) -> str:
        last, overall = profits[account.name]
        worth = money(account.curve["equity"].iloc[-1])
        return escape(f"{SHORT[account.name]:<8}{worth:>8}{_colored(last)}{_colored(overall)}")

    # Telegram has no coloured text, so a green or red mark goes in front of each amount.
    table = [
        f"{'':<8}{'Value':>8}{period:>9}{'Total':>9}",
        *map(row, strategies), "─" * 34, *map(row, compared),
    ]
    lines += ["", "<pre>" + "\n".join(table) + "</pre>", "🟢 won money  🔴 lost money"]
    if market:
        lines += ["", escape(market)]

    for account in strategies:
        portfolio, fills = account.engine.portfolio, account.history["fills"]
        trades_made = sum(pd.Timestamp(fill["time"]) > since for fill in fills)
        holdings = [f"{c} {money(portfolio.position_value(c))}" for c in portfolio.positions]
        holdings.append(f"cash {money(portfolio.cash)}")
        lines += [
            "",
            f"<b>{SHORT[account.name]}</b>"
            + (" ⛔ stopped buying (safety limit)" if account.engine.risk.halted else ""),
            f"🔁 Trades: {trades_made} in {period}, {len(fills)} in total",
            f"👜 {', '.join(holdings)}",
        ]
        if weekly:
            checks = gates[account.name]["checks"]
            lines += [
                f"📉 Worst drop so far {percent(drawdown(account.curve['nav']).min(), 1)}",
                f"🚦 Go-live checks: {sum(c['passed'] for c in checks)} of {len(checks)}",
            ]
    if failures:
        lines += ["", f"⚠️ Failed runs in the last {period}: {failures}"]
    lines += ["", "<i>Paper trading: no real money</i>"]
    return "\n".join(lines)


def _profit(curve: pd.DataFrame, since: pd.Timestamp) -> tuple[float, float]:
    """Dollars made since `since` and since the start. Deposits don't count as profit."""
    profit = curve["equity"] - curve["contributed"]
    before = profit[profit.index <= since]
    total = float(profit.iloc[-1])
    return total - (float(before.iloc[-1]) if len(before) else 0.0), total


def _colored(value: float) -> str:
    """Nine columns wide; the mark takes two of them. The dollar sign is left out to fit."""
    value = round(value, 2)
    amount = signed(value).replace("$", "")
    return f" {'🟢' if value > 0 else '🔴'}{amount:>6}" if value else f"{amount:>9}"


def _direction(value: float) -> str:
    value = round(value, 2)
    return "📈" if value > 0 else "📉" if value < 0 else "➖"
