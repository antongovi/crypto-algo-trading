"""The static dashboard: site/index.html, built from saved state only (no network)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
from markupsafe import Markup

from bot.config import Config, ConfigError
from bot.data import DataError, empty_bars, stocks
from bot.reporting import page, regime
from bot.reporting.metrics import daily_nav, drawdown, summarize, worst_drawdowns
from bot.reporting.page import LABELS, SHORT, money, number, percent, price, signed, term
from bot.reporting.validation_report import REGIME_LABELS, fan_traces
from bot.runtime.account import PaperAccount, closed_trades
from bot.runtime.benchmark import PRICES, stock_index
from bot.runtime.feed import BarStore
from bot.strategies.registry import BASELINES
from bot.validation.suite import by_regime, evidence_path

SETTLED_DAYS = 30  # yearly figures from less than this would be meaningless
CHART_DAYS = 120  # price history shown on coin charts before paper trading began
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
REGIME_TEXT = {
    "bull": ("Bull market", "BTC is above its 200-day average, and the average is rising."),
    "choppy": ("Choppy market", "BTC's price and its 200-day trend disagree."),
    "bear": ("Bear market", "BTC is below its 200-day average, and the average is falling."),
}


def build_dashboard(config: Config, root: Path, now: pd.Timestamp) -> dict[str, Any]:
    """Write the site. Returns a summary."""
    site = root / "site"
    runner_path = root / "state" / "runner.json"
    if not runner_path.is_file():
        raise ConfigError("nothing to show yet: run `paper-run` first")
    runner = json.loads(runner_path.read_text())
    accounts, unreadable = _open(config, root)
    strategies = [accounts[n] for n in config.account.strategies if n in accounts]
    evidence = {a.name: _evidence(root, a) for a in strategies}
    regimes = _regimes(root, config)

    (site / "reports").mkdir(parents=True, exist_ok=True)
    for account in strategies:
        report = evidence_path(root, account.name, account.version).with_suffix(".html")
        if report.is_file():
            shutil.copyfile(report, site / "reports" / report.name)

    view = _View(config, root, accounts, strategies, evidence, runner, regimes, now)
    html = page.render("dashboard.html", **view.context(unreadable))
    (site / "index.html").write_text(html)
    return {"page": str((site / "index.html").relative_to(root)), "bytes": len(html),
            "strategies": [a.name for a in strategies], "unreadable": unreadable}


def _open(config: Config, root: Path) -> tuple[dict[str, PaperAccount], list[str]]:
    accounts, unreadable = {}, []
    for name in (*config.account.strategies, *BASELINES):
        try:
            account = PaperAccount(config, root / "state", name)
        except ConfigError as exc:
            unreadable.append(str(exc))
            continue
        if account.history["curve"]:
            accounts[name] = account
    return accounts, unreadable


def _evidence(root: Path, account: PaperAccount) -> dict[str, Any] | None:
    path = evidence_path(root, account.name, account.version)
    return json.loads(path.read_text()) if path.is_file() else None


def _regimes(root: Path, config: Config) -> pd.Series:
    """The regime of each day up to and including today."""
    closes = BarStore(root / "state" / "bars", None, "").load("BTC", "1d")["close"]
    if closes.empty:
        return pd.Series(dtype=object)
    today = closes.index[-1] + pd.Timedelta(days=1)
    return regime.classify(pd.concat([closes, pd.Series([float("nan")], index=[today])]))


class _View:
    """Everything the template shows."""

    def __init__(
        self, config: Config, root: Path, accounts: dict[str, PaperAccount],
        strategies: list[PaperAccount], evidence: dict[str, dict | None], runner: dict[str, Any],
        regimes: pd.Series, now: pd.Timestamp,
    ) -> None:
        self.config, self.root, self.runner, self.now = config, root, runner, now
        self.accounts, self.strategies, self.evidence = accounts, strategies, evidence
        self.regimes = regimes
        self.zone = config.account.display_timezone
        # Comparisons first, so that strategies are drawn on top.
        self.shown = [accounts[n] for n in ("equal_weight", "btc_hold") if n in accounts]
        self.shown += strategies
        self.prices = stocks.load(root / PRICES)
        self.stocks = stock_index(root, accounts.get("btc_hold"))
        self.curves = {name: account.curve for name, account in accounts.items()}
        self.metrics = {
            name: summarize(self.curves[name], closed_trades(account.history), _fills(account))
            for name, account in accounts.items()
        }
        if self.stocks:
            self.shown.insert(0, self.stocks)
            self.curves["sp500"] = self.stocks.curve
            self.metrics["sp500"] = summarize(self.stocks.curve, [], [])

    def context(self, unreadable: list[str]) -> dict[str, Any]:
        return {
            "now": self.now.isoformat(),
            "updated": self._time(self.now),
            "headline": self._headline(),
            "health": self._health(unreadable),
            "regime": self._regime(),
            "cards": [self._card(account) for account in self.strategies],
            "growth": self._growth(),
            "money_table": self._money_table(),
            "stocks_old": f"{self.prices.index[-1]:%-d %b}"
            if self.stocks and stocks.is_stale(self.prices, self.now) else None,
            "drawdown": self._drawdown(),
            "metrics_table": self._metrics_table(),
            "young": max((a.days for a in self.strategies), default=0) < SETTLED_DAYS,
            "settled_days": SETTLED_DAYS,
            "details": [self._detail(account) for account in self.strategies],
            "trades": self._trades(),
            "coins": [c for c in map(self._coin, self.config.universe.coins) if c],
            "risk": self._risk(),
            "gates": [self._gate(account) for account in self.strategies],
            "failures": [
                [self._time(f["time"]), "; ".join(f["errors"])]
                for f in reversed(self.runner["failures"][-10:])
            ],
        }

    # --- Overview

    def _headline(self) -> tuple[str, str]:
        """The result, and what the same money would have done elsewhere."""
        if not self.strategies:
            return "No strategy is running yet.", ""
        profit = sum(self.metrics[a.name]["pnl_usd"] for a in self.strategies)
        paid_in = sum(self.metrics[a.name]["contributed_usd"] for a in self.strategies)
        days = max(a.days for a in self.strategies)
        result = (
            f"is up {money(profit)}" if round(profit, 2) > 0
            else f"is down {money(-profit)}" if round(profit, 2) < 0 else "hasn't changed"
        )
        text = f"After {days} {'day' if days == 1 else 'days'}, {money(paid_in)} of pretend money {result}."
        others = []
        for rival, what in (("btc_hold", "holding BTC"), ("sp500", "an S&P 500 fund")):
            if rival in self.metrics:
                result = self.metrics[rival]["total_return"] * paid_in
                others.append(f"{what} would have {'lost' if result < 0 else 'made'} {money(abs(result))}")
        sentence = " and ".join(others)
        return text, f"{sentence[:1].upper()}{sentence[1:]}." if others else ""

    def _health(self, unreadable: list[str]) -> dict[str, str]:
        last, success = self.runner["last_run"], self.runner["last_success"]
        if unreadable:
            return {"kind": "bad", "text": "Problem", "detail": "; ".join(unreadable)}
        if last != success:
            detail = f"last good run {self._time(success)}" if success else "no good run yet"
            return {"kind": "bad", "text": "Last run had a problem", "detail": detail}
        return {"kind": "good", "text": "Bot running", "detail": f"last run {self._time(last)}"}

    def _regime(self) -> dict[str, str] | None:
        if self.regimes.empty or not isinstance(self.regimes.iloc[-1], str):
            return None
        text, detail = REGIME_TEXT[self.regimes.iloc[-1]]
        return {"text": text, "detail": detail}

    def _card(self, account: PaperAccount) -> dict[str, Any]:
        metrics, name = self.metrics[account.name], account.name
        gate = self._gate(account)
        recent = self.now - pd.Timedelta(days=7)
        against = [
            {"label": f"Against {what}", "text": percent(gap, 1, True), "kind": _tone(gap)}
            for rival, what in (("btc_hold", "BTC"), ("sp500", "S&P 500")) if rival in self.metrics
            for gap in [metrics["total_return"] - self.metrics[rival]["total_return"]]
        ]
        band = self._band(account)
        if account.engine.risk.halted:
            status = ("bad", "Stopped buying")
        elif band and band["kind"] == "bad":
            status = ("warn", "Outside expected range")
        elif gate["ready"]:
            status = ("good", "Ready for live")
        else:
            status = ("none", "Testing")
        return {
            "name": name, "label": LABELS[name], "status": status, "gate": gate,
            "value": money(metrics["final_equity_usd"]), "profit": signed(metrics["pnl_usd"]),
            "profit_kind": _tone(metrics["pnl_usd"]),
            "return": percent(metrics["total_return"], 1, True),
            "against": against,
            "drop": percent(metrics["max_drawdown"], 1),
            "trades": sum(pd.Timestamp(f["time"]) > recent for f in account.history["fills"]),
            "holdings": self._holdings(account),
        }

    def _holdings(self, account: PaperAccount) -> list[dict[str, Any]]:
        portfolio = account.engine.portfolio
        parts = [(coin, portfolio.position_value(coin)) for coin in portfolio.positions]
        parts = sorted(parts, key=lambda item: -item[1]) + [("Cash", portfolio.cash)]
        return [{"name": n, "value": money(v), "share": v / portfolio.equity} for n, v in parts]

    def _growth(self) -> Markup:
        traces = []
        for account in self.shown:
            curve = self.curves[account.name]
            start = pd.Timestamp(account.started)
            x = [self._stamp(start), *map(self._stamp, curve.index)]
            traces.append(page.line(
                account.name, x, [100.0, *(100 * curve["nav"])], hovertemplate="$%{y:.2f}",
                **_style(account.name)))
        menu = {
            "type": "buttons", "direction": "right", "x": 1, "xanchor": "right", "y": -0.12,
            "yanchor": "top", "showactive": False, "bgcolor": "$surface", "bordercolor": "$axis",
            "font": {"color": "$muted", "size": 12}, "pad": {"t": 8},
            "buttons": [
                {"label": "Normal scale", "method": "relayout", "args": [{"yaxis.type": "linear"}]},
                {"label": "Log scale", "method": "relayout", "args": [{"yaxis.type": "log"}]},
            ],
        }
        return page.chart(traces, {
            "yaxis": {"tickprefix": "$", "title": {"text": "Value of $100"}, "nticks": 6},
            "updatemenus": [menu], "margin": {"b": 60},
        }, 380)

    def _money_table(self) -> Markup:
        rows = []
        for name in self._order():
            m = self.metrics[name]
            rows.append([
                SHORT[name], money(m["final_equity_usd"]),
                _colored(m["pnl_usd"], signed(m["pnl_usd"])),
                _colored(m["total_return"], percent(m["total_return"], 2, True)),
                money(m["contributed_usd"]),
            ])
        return page.table(["", "Worth now", "Won or lost", term("Total return"), "Paid in"], rows)

    def _order(self) -> list[str]:
        names = [a.name for a in self.strategies]
        return names + [n for n in ("sp500", *BASELINES) if n in self.metrics]

    # --- Strategies

    def _drawdown(self) -> Markup:
        traces = [
            page.line(a.name, [self._stamp(t) for t in (a.started, *self.curves[a.name].index)],
                      [0.0, *drawdown(self.curves[a.name]["nav"])], hovertemplate="%{y:.1%}",
                      **_style(a.name))
            for a in self.shown
        ]
        low = min((min(trace["y"]) for trace in traces), default=0.0)
        return page.chart(
            traces, {"yaxis": {"tickformat": ".0%" if low < -0.05 else ".1%", "range": [min(low * 1.1, -0.01), 0.0005]}}, 280)

    def _metrics_table(self) -> Markup:
        rows = [
            ("Total return", "total_return", lambda v: percent(v, 1), False),
            ("Max drawdown", "max_drawdown", lambda v: percent(v, 1), False),
            ("Growth per year", "cagr", percent, True), ("Sharpe", "sharpe", number, True),
            ("Sortino", "sortino", number, True), ("Calmar", "calmar", number, True),
            ("Trades", "trades", lambda v: number(v, 0), False),
            ("Trades per week", "trades_per_week", lambda v: number(v, 1), False),
            ("Win rate", "win_rate", percent, False),
            ("Profit factor", "profit_factor", number, False),
            ("Average win", "average_win_usd", money, False),
            ("Average loss", "average_loss_usd", money, False),
            ("Time invested", "exposure", percent, False),
            ("Fees", "fees_usd", money, False), ("Slippage", "slippage_usd", money, False),
            ("Costs vs gross profit", "costs_pct_of_gross_profit", percent, False),
        ]
        names = [n for n in self._order() if n != "cash"]
        closing = {"trades", "trades_per_week"}

        def cell(name: str, key: str, show: Any, needs_time: bool) -> str:
            if (needs_time and len(self.curves[name].resample("1D")) < SETTLED_DAYS) or (
                key in closing and name in (*BASELINES, "sp500")
            ):
                return "–"
            return show(self.metrics[name][key])

        return page.table(
            ["", *(SHORT[n] for n in names)],
            [[term(title), *(cell(n, *rest) for n in names)] for title, *rest in rows],
        )

    def _detail(self, account: PaperAccount) -> dict[str, Any]:
        name = account.name
        nav = daily_nav(self.curves[name])
        return {
            "name": name, "label": LABELS[name], "fan": self._fan(account),
            "band": self._band(account), "months": self._months(nav),
            "worst": self._worst(nav), "regimes": self._by_regime(nav),
        }

    def _band(self, account: PaperAccount) -> dict[str, str] | None:
        """Is the paper result inside what the backtest led us to expect?"""
        evidence = self.evidence[account.name]
        if not evidence or account.days < 1:
            return None
        bands = evidence["expected_range"]
        day = min(account.days, len(bands["return_p5"])) - 1
        low, high = bands["return_p5"][day], bands["return_p95"][day]
        result = self.metrics[account.name]["total_return"]
        days = f"{account.days} day{'' if account.days == 1 else 's'}"
        detail = (f"After {days}: {percent(result, 1, True)}. "
                  f"Expected between {percent(low, 1, True)} and {percent(high, 1, True)}.")
        if result < low:
            return {"kind": "bad", "text": "Worse than expected", "detail": detail}
        if result > high:
            return {"kind": "warn", "text": "Better than expected, so probably luck", "detail": detail}
        return {"kind": "good", "text": "Inside the expected range", "detail": detail}

    def _fan(self, account: PaperAccount) -> Markup | None:
        evidence = self.evidence[account.name]
        if not evidence:
            return None
        curve = self.curves[account.name]
        length = len(evidence["expected_range"]["return_p50"])
        days = [(t - pd.Timestamp(account.started)) / pd.Timedelta(days=1) for t in curve.index]
        traces = fan_traces(account.name, evidence["expected_range"])
        traces[-1]["line"] = {"color": f"${account.name}", "width": 1.5, "dash": "dot"}
        latest = days[-1]
        traces.append(page.line(
            account.name, [0, *days], [0, *(curve["nav"] - 1)], "Paper trading",
            mode="lines+markers" if len(days) < 20 else "lines", marker={"size": 7},
            line={"width": 3, "color": "$ink"}, hovertemplate="%{y:.1%}"))
        shown = next((d for d in (30, 90, 180) if latest <= 0.8 * d), length)
        inside = [v for key in ("return_p5", "return_p95")
                  for v in evidence["expected_range"][key][:shown]] + list(curve["nav"] - 1)
        low, high = min(inside), max(inside)
        room = 0.08 * (high - low)
        return page.chart(traces, {
            "xaxis": {"title": {"text": "Days of paper trading"}, "range": [0, shown]},
            "yaxis": {"tickformat": ".0%", "range": [low - room, high + room]},
        }, 340)

    def _months(self, nav: pd.Series) -> Markup:
        ends = nav.groupby([nav.index.year, nav.index.month]).last()
        starts = ends.shift()
        starts.iloc[0] = nav.iloc[0]
        returns = ends / starts - 1
        # The first entry is the starting value, which can fall in the month before trading began.
        first = (nav.index[1].year, nav.index[1].month)
        returns = returns[returns.index >= first]
        # Only months seen so far, which keeps the table narrow in the first year.
        months = sorted({m for _, m in returns.index})
        rows = []
        for year in sorted({y for y, _ in returns.index}, reverse=True):
            values = [returns.get((year, month)) for month in months]
            whole = float((1 + returns[returns.index.get_level_values(0) == year]).prod() - 1)
            rows.append([str(year), _heat(whole), *map(_heat, values)])
        return page.table(["", "Whole year", *(MONTHS[m - 1] for m in months)], rows)

    def _worst(self, nav: pd.Series) -> Markup | None:
        found = worst_drawdowns(nav)
        if not found:
            return None
        return page.table(
            ["Peak", "Drop", "Lowest", "Recovered"],
            [[_day(d["peak"]), percent(d["depth"], 1), _day(d["low"]),
              _day(d["recovered"]) if d["recovered"] is not None else "not yet"] for d in found],
        )

    def _by_regime(self, nav: pd.Series) -> Markup | None:
        found = by_regime(nav.pct_change().dropna(), self.regimes)
        if not found:
            return None
        return page.table(
            ["Market", "Days", "Return"],
            [[REGIME_LABELS[k], v["days"], percent(v["return"], 1, True)] for k, v in found.items()],
        )

    # --- Trades

    def _trades(self) -> dict[str, Any]:
        fills = [(a, f) for a in self.strategies for f in a.history["fills"]]
        fills.sort(key=lambda item: item[1]["time"], reverse=True)
        results = {
            (a.name, t["coin"], t["exit_time"]): t
            for a in self.strategies for t in a.history["trades"]
        }

        def result(account: PaperAccount, fill: dict) -> Any:
            trade = results.get((account.name, fill["coin"], fill["time"]))
            if fill["side"] == "buy" or not trade:
                return ""
            return _colored(trade["pnl"], f"{signed(trade['pnl'])} ({percent(trade['return_pct'], 1, True)})")

        rows = [
            [f"{self._local(f['time']):%-d %b}",
             f"{'Bought' if f['side'] == 'buy' else 'Sold'} {f['coin']}", result(a, f),
             money(f["quantity"] * f["price"]), price(f["price"]), SHORT[a.name], f["reason"],
             self._time(f["time"])]
            for a, f in fills[:200]
        ]
        waiting = [
            f"{SHORT[a.name]} will {o['side']} {o['coin']}" for a in self.strategies for o in a.pending()
        ]
        header = ["Day", "Order", "Result", "Amount", "Price", "Strategy", "Why", "Exact time"]
        return {"table": page.table(header, rows) if rows else None, "count": len(fills),
                "waiting": waiting}

    def _coin(self, coin: str) -> dict[str, Any] | None:
        path = self.root / "state" / "bars"
        bars = BarStore(path, None, "").load(coin, "1d") if path.is_dir() else empty_bars()
        if bars.empty or not self.strategies:
            return None
        started = min(pd.Timestamp(a.started) for a in self.strategies)
        bars = bars[bars.index >= started - pd.Timedelta(days=CHART_DAYS)]
        closes = bars.index + pd.Timedelta(days=1)
        traces = [page.line("btc_hold", [self._stamp(t) for t in closes], list(bars["close"]), "Price",
                            line={"color": "$muted", "width": 1.5}, hovertemplate="$%{y:,.4~f}")]
        count = 0
        for account in self.strategies:
            for side, symbol in (("buy", "triangle-up"), ("sell", "triangle-down")):
                fills = [f for f in account.history["fills"]
                         if f["coin"] == coin and f["side"] == side]
                count += len(fills)
                if fills:
                    traces.append({
                        "type": "scatter", "mode": "markers",
                        "name": f"{SHORT[account.name]} {'bought' if side == 'buy' else 'sold'}",
                        "x": [self._stamp(f["time"]) for f in fills], "y": [f["price"] for f in fills],
                        "marker": {"symbol": symbol, "size": 13, "color": f"${account.name}",
                                   "line": {"color": "$surface", "width": 2}},
                        "hovertemplate": "$%{y:,.4~f}",
                    })
        start_line = {"type": "line", "x0": self._stamp(started), "x1": self._stamp(started),
                      "yref": "paper", "y0": 0, "y1": 1,
                      "line": {"color": "$axis", "width": 1, "dash": "4px,4px"}}
        layout = {"yaxis": {"tickprefix": "$", "nticks": 6}, "shapes": [start_line]}
        return {"name": coin, "chart": page.chart(traces, layout, 320), "fills": count}

    # --- Risk and gate

    def _risk(self) -> dict[str, Any]:
        limit = self.config.risk.max_drawdown_halt
        rows = []
        for account in self.strategies:
            risk, portfolio = account.engine.risk, account.engine.portfolio
            drop = 1 - portfolio.nav / risk.peak_nav
            rows.append({
                "label": LABELS[account.name], "name": account.name,
                "kind": "bad" if risk.halted else "warn" if risk.day_paused or drop > limit / 2 else "good",
                "text": f"Stopped buying: {risk.halted}" if risk.halted
                else "Buying paused until tomorrow" if risk.day_paused else "Normal",
                "drop": percent(-drop if drop > 0 else 0.0, 1), "used": min(drop / limit, 1.0),
                "invested": percent(1 - portfolio.cash / portfolio.equity),
            })
        return {"limit": percent(limit), "rows": rows,
                "trading_enabled": self.config.risk.trading_enabled}

    def _gate(self, account: PaperAccount) -> dict[str, Any]:
        gate = self.runner["gates"].get(account.name, {"ready": False, "checks": []})
        evidence = self.evidence[account.name]
        report = evidence_path(self.root, account.name, account.version).with_suffix(".html")
        return {
            "label": LABELS[account.name], "name": account.name, "ready": gate["ready"],
            "checks": gate["checks"], "passed": sum(c["passed"] for c in gate["checks"]),
            "verdict": evidence["verdict"] if evidence else "not validated",
            "facts": self._validation_facts(evidence) if evidence else None,
            "report": f"reports/{report.name}" if report.is_file() else None,
        }

    def _validation_facts(self, evidence: dict[str, Any]) -> Markup:
        periods = [("Building,", evidence["period"], evidence["metrics"])]
        for title, key in (("Unseen,", "holdout"), ("Unseen,", "early")):
            if tested := evidence.get(key):
                periods.append((title, tested["period"], {
                    "without_stop": tested["metrics"], "btc_hold": tested["btc_hold"]}))
        return page.table(
            ["Period", "Return", "S&P 500", "Holding BTC", "Worst drop", "BTC's worst drop"],
            [[f"{title} {start[:4]}–{end[2:4]}", percent(m["without_stop"]["total_return"], 0, True), self._stocks_over(start, end),
              percent(m["btc_hold"]["total_return"], 0, True), percent(m["without_stop"]["max_drawdown"]),
              percent(m["btc_hold"]["max_drawdown"])] for title, (start, end), m in periods],
        )

    def _stocks_over(self, start: str, end: str) -> str:
        times = pd.DatetimeIndex([start, pd.Timestamp(end) + pd.Timedelta(days=1)], tz="UTC")
        try:
            first, last = stocks.value_at(self.prices, times)
        except DataError:
            return "–"
        return percent(last / first - 1, 0, True)

    # --- Time

    def _local(self, time: Any) -> pd.Timestamp:
        return pd.Timestamp(time).tz_convert(self.zone)

    def _time(self, time: Any) -> str:
        return f"{self._local(time):%-d %b, %H:%M}"

    def _stamp(self, time: Any) -> str:
        """For chart axes, which would otherwise show UTC."""
        return f"{self._local(time):%Y-%m-%dT%H:%M}"


class _Fill:
    """The two numbers `summarize` needs from a fill."""

    def __init__(self, row: dict[str, Any]) -> None:
        self.fee, self.slippage = row["fee"], row["slippage"]


def _fills(account: PaperAccount) -> list[_Fill]:
    return [_Fill(row) for row in account.history["fills"]]


def _style(name: str) -> dict[str, Any]:
    """Dashes set shares apart from the grey lines that hold coins."""
    return {"line": {"dash": "6px,3px"}} if name == "sp500" else {}


def _tone(value: float) -> str:
    return "up" if value > 0.00005 else "down" if value < -0.00005 else ""


def _colored(value: float, text: str) -> Markup:
    return Markup('<span class="{}">{}</span>').format(_tone(value), text)


def _heat(value: float | None) -> Markup | str:
    """A table cell shaded blue for gains and red for losses, strongest at 20%."""
    if value is None or value != value:
        return ""
    strength = round(min(abs(value) / 0.20, 1) * 60)
    color = "positive" if value >= 0 else "negative"
    return Markup(
        '<span class="heat" style="background:color-mix(in srgb,var(--{}) {}%,transparent)">{}</span>'
    ).format(color, strength, percent(value, 1, True))


def _day(time: pd.Timestamp) -> str:
    return f"{time:%-d %b %Y}"
