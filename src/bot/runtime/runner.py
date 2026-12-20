"""One run of the bot: process every bar that closed since the last run.

Runs can be late, repeated or missed. Each bar is processed exactly once, whatever happens.
A problem with one strategy doesn't stop the others, but always ends in an alert and a failed
run.
"""

from __future__ import annotations

import copy
import json
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from bot.config import Config, ConfigError, Mode
from bot.data import DataError, Unavailable, Unreachable, stocks
from bot.runtime import messages
from bot.runtime.account import PaperAccount, write_json
from bot.runtime.benchmark import PRICES, stock_index
from bot.runtime.feed import BarStore
from bot.runtime.gate import evaluate
from bot.runtime.telegram import Telegram, TelegramError
from bot.strategies.registry import BASELINES

LATE = pd.Timedelta(hours=12)  # a gap worth mentioning once the bot is back
REPEAT_ALERT = pd.Timedelta(hours=6)
KEEP_FAILURES = pd.Timedelta(days=90)
SUMMARY_HOUR = 8  # local time; every day; on Mondays it covers the week

NEW_RUNNER = {
    "last_run": None, "last_success": None, "failures": [], "gates": {}, "daily": None, "weekly": None,
    "last_alert": None, "outbox": [], "replay_differences": {}, "explained_gaps": {},
}


class Runner:
    def __init__(self, config: Config, root: Path, client: Any, telegram: Telegram) -> None:
        self.config = config
        self.root = root
        self.client = client
        self.telegram = telegram
        self.folder = root / "state"
        self.path = self.folder / "runner.json"
        self.state = copy.deepcopy(NEW_RUNNER) | (
            json.loads(self.path.read_text()) if self.path.is_file() else {}
        )
        self.bars = BarStore(self.folder / "bars", client, config.universe.live.quote)
        self.errors: list[str] = []
        self.unexplained = False  # an error other than a temporary outage

    def run(self, now: pd.Timestamp, reset_breaker: str | None = None) -> dict[str, Any]:
        """Returns a summary. `errors` is non-empty if anything went wrong."""
        accounts = self._open_accounts()
        if reset_breaker:
            self._reset(accounts, reset_breaker)
        ready = self._update_bars(accounts, now)

        processed = {}
        for name, account in list(accounts.items()):
            needs = account.strategy.data_needs()
            if not all(ready.get((coin, tf)) for tf, coins in needs.items() for coin in coins):
                continue
            if self._guard(name, lambda a=account: processed.update({a.name: self._advance(a)})):
                # Drop half-finished work: go back to the last saved state.
                accounts[name] = PaperAccount(self.config, self.folder, name)

        try:
            stocks.update(self.root / PRICES, now)
            compared = "up to date"
        except DataError as exc:  # only a comparison; trading doesn't depend on it
            compared = str(exc)
        self._judge_gates(accounts, now)
        self._summaries(accounts, now)
        self._finish(now)
        return {
            "bars_processed": processed,
            "telegram": "sent" if self.telegram.configured else "not configured",
            "gates": {n: f"{sum(c['passed'] for c in g['checks'])}/{len(g['checks'])}"
                      for n, g in self.state["gates"].items()},
            "sp500": compared,
            "errors": self.errors,
        }

    # --- Steps

    def _open_accounts(self) -> dict[str, PaperAccount]:
        accounts = {}
        for name in (*self.config.account.strategies, *BASELINES):
            settings = self.config.strategies.get(name)
            if settings and settings.mode is not Mode.PAPER:
                self._problem(name, ConfigError(f"mode '{settings.mode}' is not available yet"))
                continue
            self._guard(
                name, lambda n=name: accounts.update({n: PaperAccount(self.config, self.folder, n)})
            )
        return accounts

    def _reset(self, accounts: dict[str, PaperAccount], name: str) -> None:
        if name not in accounts or not accounts[name].engine.risk:
            self._problem("reset", ConfigError(f"no such strategy: {name}"))
            return
        accounts[name].reset_breaker()
        accounts[name].save()
        self._say(messages.alert(name, "drawdown stop reset by hand; it may buy again"))

    def _update_bars(self, accounts: dict[str, PaperAccount], now: pd.Timestamp) -> dict:
        needed = {
            (coin, timeframe)
            for account in accounts.values()
            for timeframe, coins in account.strategy.data_needs().items() for coin in coins
        }
        ready: dict[tuple[str, str], bool] = {}

        def update(coin: str, timeframe: str) -> None:
            result = self.bars.update(coin, timeframe, now)
            ready[coin, timeframe] = result.ready
            for note in result.notes:
                self._say(f"ℹ️ {note}")

        for coin, timeframe in sorted(needed):
            problem = self._guard("prices", lambda c=coin, t=timeframe: update(c, t))
            if isinstance(problem, Unreachable):
                break  # the others would only time out too
        return ready

    def _advance(self, account: PaperAccount) -> int:
        needs = account.strategy.data_needs()
        market = {tf: {c: self.bars.load(c, tf) for c in coins} for tf, coins in needs.items()}
        before = {key: len(rows) for key, rows in account.history.items()}
        journal = account.advance(market)
        if not journal.curve_rows:
            return 0
        self._note_prices(account)
        differences = account.replay_differences(market)
        self.state["replay_differences"][account.name] = len(differences)
        self.state["explained_gaps"][account.name] = _gaps(account, market)
        account.save()

        if account.engine.risk:
            new = {key: rows[before[key]:] for key, rows in account.history.items()}
            zone = self.config.account.display_timezone
            for text in messages.trades(account.name, new["fills"], new["trades"], zone):
                self._say(text)
            for event in new["events"]:
                if event["alert"]:
                    self._say(messages.alert(account.name, event["text"]))
        if differences:
            raise DataError("replay differs from paper trading: " + "; ".join(differences))
        return len(journal.curve_rows)

    def _note_prices(self, account: PaperAccount) -> None:
        """Record what the market is asking right now for orders that would be sent now."""
        for order in account.pending():
            if order["id"] in account.seen_prices:
                continue
            try:
                symbol = f"{order['coin']}/{self.config.universe.live.quote}"
                ticker = self.client.fetch_ticker(symbol)
                account.seen_prices[order["id"]] = float(
                    ticker["ask"] if order["side"] == "buy" else ticker["bid"]
                )
            except Exception as exc:  # noqa: BLE001 - only a measurement; trading goes on
                self._say(f"ℹ️ Couldn't measure the price for {order['id']} ({type(exc).__name__})")

    def _judge_gates(self, accounts: dict[str, PaperAccount], now: pd.Timestamp) -> None:
        current = self.config.account.strategies
        self.state["gates"] = {n: g for n, g in self.state["gates"].items() if n in current}
        for name in self.config.account.strategies:
            if name not in accounts or "btc_hold" not in accounts:
                continue
            health = {
                "failures": self.state["failures"],
                "replay_differences": self.state["replay_differences"].get(name, 0),
                "explained_gaps": self.state["explained_gaps"].get(name, 0),
            }

            def judge(account: PaperAccount = accounts[name]) -> None:
                gate = evaluate(self.config, self.root, account, accounts["btc_hold"], health, now)
                was_ready = self.state["gates"].get(account.name, {}).get("ready", False)
                if gate["ready"] != was_ready:
                    self._say(messages.gate_change(account.name, gate, account.days))
                self.state["gates"][account.name] = gate

            self._guard(name, judge)

    def _summaries(self, accounts: dict[str, PaperAccount], now: pd.Timestamp) -> None:
        local = now.tz_convert(self.config.account.display_timezone)
        week = f"{local.isocalendar().year}-W{local.isocalendar().week:02d}"
        today = local.date().isoformat()
        first_run = self.state["last_run"] is None
        if first_run:
            self.state["daily"], self.state["weekly"] = today, week  # nothing to report yet
        if local.hour < SUMMARY_HOUR:
            return
        strategies = [accounts[n] for n in self.config.account.strategies if n in accounts]
        baselines = [accounts[n] for n in BASELINES if n in accounts and n != "cash"]

        def write(weekly: bool) -> None:
            since = now - pd.Timedelta(days=7 if weekly else 1)
            failures = sum(pd.Timestamp(f["time"]) > since for f in self.state["failures"])
            gates = self.state["gates"]
            shares = stock_index(self.root, accounts.get("btc_hold"))
            btc = self.bars.load("BTC", "1d")["close"]
            text = messages.summary(
                strategies, baselines, gates, failures, local, weekly, shares,
                messages.market_line(btc),
            )
            self._say(text, rich=True)

        # On Mondays the weekly summary takes the place of the daily one.
        if self.state["weekly"] != week:
            self._guard("weekly summary", lambda: write(weekly=True))
        elif self.state["daily"] != today:
            self._guard("daily summary", lambda: write(weekly=False))
        self.state["daily"], self.state["weekly"] = today, week

    def _finish(self, now: pd.Timestamp) -> None:
        """Record how the run went, then send messages. Unsent ones are kept for next time."""
        stamp = now.isoformat()
        last = self.state["last_success"]
        self.state["failures"] = [
            f for f in self.state["failures"] if pd.Timestamp(f["time"]) > now - KEEP_FAILURES
        ]
        if self.errors:
            if self.unexplained:
                self.state["failures"].append({"time": stamp, "errors": list(self.errors)})
            alerted = self.state["last_alert"]
            if (
                not alerted or alerted["errors"] != self.errors
                or now - pd.Timestamp(alerted["time"]) >= REPEAT_ALERT
            ):
                self._say(messages.failure(self.errors))
                self.state["last_alert"] = {"time": stamp, "errors": list(self.errors)}
        else:
            if last and (silent := now - pd.Timestamp(last)) >= LATE:
                self._say(messages.late(silent / pd.Timedelta(hours=1)))
            self.state["last_success"] = stamp
            self.state["last_alert"] = None
        if self.state["last_run"] is None:
            self._say("👋 Paper trading has started. You'll get a message for every trade, any "
                      "problem, a short summary every morning and a longer one on Mondays.")
        self.state["last_run"] = stamp
        write_json(self.path, self.state)

        if not self.telegram.configured:
            self.state["outbox"] = []
        while self.state["outbox"]:
            try:
                message = self.state["outbox"][0]
                link = self.config.account.dashboard_url if message["rich"] else None
                self.telegram.send(message["text"], message["rich"], link)
            except TelegramError as exc:
                self.errors.append(str(exc))
                break
            self.state["outbox"].pop(0)
        write_json(self.path, self.state)

    # --- Helpers

    def _say(self, text: str, rich: bool = False) -> None:
        self.state["outbox"].append({"text": text, "rich": rich})

    def _guard(self, what: str, action: Callable[[], None]) -> Exception | None:
        """Run one step; a failure is recorded instead of stopping the whole run."""
        try:
            action()
        except Exception as exc:  # noqa: BLE001 - reported, and the run is marked as failed
            self._problem(what, exc)
            return exc
        return None

    def _problem(self, what: str, exc: Exception) -> None:
        self.unexplained |= not isinstance(exc, Unavailable)
        if not isinstance(exc, (ConfigError, DataError)):
            traceback.print_exception(exc)
        text = f"{what}: {exc}" if str(exc) else f"{what}: {type(exc).__name__}"
        self.errors.append(text[:500])


def _gaps(account: PaperAccount, market: dict) -> int:
    """Bars the exchange itself never published since the account started."""
    own = market[account.strategy.timeframe]
    times = pd.DatetimeIndex(sorted(set().union(*(bars.index for bars in own.values()))))
    times = times[(times >= pd.Timestamp(account.started)) & (times <= account.engine.last_bar)]
    return account.missing_bars() - (len(times) - len(account.history["curve"])) if len(times) else 0
