"""One strategy's paper account: its engine plus its full history, saved as one JSON file.

State and history are written together in one step, so a crash can never leave them disagreeing.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from bot.config import Config, ConfigError, Deposits
from bot.data import BAR_LENGTH
from bot.engine.engine import CURVE_COLUMNS, Engine, Journal, paper_engine
from bot.engine.orders import Fill, Side
from bot.engine.portfolio import ClosedTrade
from bot.strategies.base import Market
from bot.strategies.registry import create

HISTORY = ("curve", "fills", "trades", "events")


class PaperAccount:
    def __init__(self, config: Config, folder: Path, name: str) -> None:
        self.config = config
        self.folder = folder
        self.name = name
        self.path = folder / f"{name}.json"
        settings = config.strategies.get(name)
        self.version = settings.version if settings else "baseline"
        self.settings = _settings(config, name)
        self.engine = self._new_engine()
        self.started: str | None = None  # opening time of the first bar processed
        # Things changed by hand while running. A replay applies them at the same moments.
        self.interventions: list[dict[str, Any]] = []
        self.environment: dict[str, Any] = {}
        self.history: dict[str, list] = {key: [] for key in HISTORY}
        # Market price when each order would really have been sent, by order id.
        self.seen_prices: dict[str, float] = {}
        self._load()

    @property
    def strategy(self):
        return self.engine.strategy

    @property
    def curve(self) -> pd.DataFrame:
        frame = pd.DataFrame(self.history["curve"], columns=CURVE_COLUMNS)
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
        return frame.set_index("time")

    @property
    def days(self) -> int:
        """Whole days of paper trading so far."""
        if self.started is None:
            return 0
        end = self.engine.last_bar + BAR_LENGTH[self.strategy.timeframe]
        return (end - pd.Timestamp(self.started)).days

    def advance(self, market: Market) -> Journal:
        """Process new bars. On the very first run, begin with the latest closed bar."""
        self._sync_environment()
        start = None
        if self.started is None:
            start = min(bars.index[-1] for bars in market[self.strategy.timeframe].values())
        journal = self.engine.advance(market, start=start)
        if self.started is None and journal.curve_rows:
            self.started = (
                journal.curve_rows[0][0] - BAR_LENGTH[self.strategy.timeframe]
            ).isoformat()
        for key, rows in journal_rows(journal).items():
            self.history[key] += rows
        for row in self.history["fills"][len(self.history["fills"]) - len(journal.fills):]:
            row["seen_price"] = self.seen_prices.pop(row["order"], None)
        return journal

    def reset_breaker(self) -> None:
        self._intervene({"reset_breaker": True})

    def pending(self) -> list[dict[str, Any]]:
        return self.engine.broker.to_dict()["pending"]

    def replay_differences(self, market: Market) -> list[str]:
        """Re-run everything from the start in one go and compare with what really happened."""
        if self.started is None:
            return []
        engine = self._new_engine()
        step = BAR_LENGTH[engine.strategy.timeframe]
        start, fills = pd.Timestamp(self.started), []
        for change in self.interventions:
            if change["after_bar"]:
                until = pd.Timestamp(change["after_bar"]) + step
                fills += journal_rows(engine.advance(market, start, until))["fills"]
            _apply(engine, change)
        end = self.engine.last_bar + step
        fills += journal_rows(engine.advance(market, start, end))["fills"]

        differences = []
        recorded = [
            {k: v for k, v in fill.items() if k != "seen_price"} for fill in self.history["fills"]
        ]
        if not same(fills, recorded):
            differences.append(
                f"the trades differ ({len(fills)} in the replay, {len(recorded)} recorded)"
            )
        if not same(*(json.loads(json.dumps(e.to_dict())) for e in (engine, self.engine))):
            differences.append("the final account state differs")
        return differences

    def missing_bars(self) -> int:
        """Bars between the first and last processed that were never processed."""
        if self.started is None:
            return 0
        step = BAR_LENGTH[self.strategy.timeframe]
        expected = (self.engine.last_bar - pd.Timestamp(self.started)) // step + 1
        return expected - len(self.history["curve"])

    def save(self) -> None:
        content = {
            "name": self.name,
            "version": self.version,
            "settings": self.settings,
            "started": self.started,
            "environment": self.environment,
            "interventions": self.interventions,
            "seen_prices": self.seen_prices,
            "engine": self.engine.to_dict(),
            "history": self.history,
        }
        write_json(self.path, content)

    def _load(self) -> None:
        if not self.path.is_file():
            return
        raw = json.loads(self.path.read_text())
        if raw["version"] != self.version:
            # A new version starts from zero; its evidence can't be mixed with the old one's.
            archive = self.folder / "archive" / f"{self.name}_{raw['version']}.json"
            archive.parent.mkdir(exist_ok=True)
            if archive.exists():
                raise ConfigError(f"{self.name}: version {raw['version']} was already archived")
            self.path.replace(archive)
            return
        if raw["settings"] != self.settings:
            raise ConfigError(
                f"{self.name}: settings changed while paper trading; give it a new version"
            )
        self.started = raw["started"]
        self.environment = raw["environment"]
        self.interventions = raw["interventions"]
        self.seen_prices = raw["seen_prices"]
        self.history = raw["history"]
        self.engine.restore(raw["engine"])
        _apply(self.engine, {"environment": self.environment})

    def _new_engine(self) -> Engine:
        strategy = create(self.config, self.name)
        return paper_engine(self.config, strategy, self.config.strategies.get(self.name))

    def _sync_environment(self) -> None:
        """Note when the kill switch or the deposit plan was changed in the config."""
        current = {
            "trading_enabled": self.config.risk.trading_enabled,
            "deposits": dataclasses.asdict(self.config.account.deposits),
        }
        if current != self.environment:
            self.environment = current
            self._intervene({"environment": current})

    def _intervene(self, change: dict[str, Any]) -> None:
        last = self.engine.last_bar
        change = {"after_bar": last.isoformat() if last is not None else None, **change}
        self.interventions.append(change)
        _apply(self.engine, change)


def _apply(engine: Engine, change: dict[str, Any]) -> None:
    if environment := change.get("environment"):
        engine.deposits = Deposits(**environment["deposits"])
        if engine.risk:
            engine.risk.risk = dataclasses.replace(
                engine.risk.risk, trading_enabled=environment["trading_enabled"]
            )
    if change.get("reset_breaker") and engine.risk:
        engine.risk.reset()


def _settings(config: Config, name: str) -> dict[str, Any]:
    """Everything that shapes decisions and results, apart from `environment`."""
    strategy = create(config, name)
    result: dict[str, Any] = {
        "timeframe": strategy.timeframe,
        "coins": list(strategy.coins),
        "params": strategy.params,
        "costs": dataclasses.asdict(config.costs),
        "initial_cash_usd": config.account.initial_cash_usd,
        "feed": f"{config.universe.live.source} {config.universe.live.quote}",
    }
    if settings := config.strategies.get(name):
        result |= {
            "max_positions": settings.max_positions,
            "max_exposure": settings.max_exposure,
            "max_drawdown_halt": config.risk.max_drawdown_halt,
            "hard_limits": dataclasses.asdict(config.risk.hard_limits),
        }
    return json.loads(json.dumps(result))


def journal_rows(journal: Journal) -> dict[str, list]:
    """A journal as JSON-safe rows."""
    return {
        "curve": [[row[0].isoformat(), *row[1:]] for row in journal.curve_rows],
        "fills": [_fill_row(fill) for fill in journal.fills],
        "trades": [_trade_row(trade) for trade in journal.trades],
        "events": [
            {"time": e.time.isoformat(), "text": e.text, "coin": e.coin, "alert": e.alert}
            for e in journal.events
        ],
    }


def _fill_row(fill: Fill) -> dict[str, Any]:
    return {
        "order": fill.order.id, "time": fill.time.isoformat(), "coin": fill.order.coin,
        "side": str(fill.order.side), "quantity": fill.quantity, "price": fill.price,
        "fee": fill.fee, "slippage": fill.slippage, "reason": fill.order.reason,
    }


def _trade_row(trade: ClosedTrade) -> dict[str, Any]:
    row = dataclasses.asdict(trade)
    row |= {"entry_time": trade.entry_time.isoformat(), "exit_time": trade.exit_time.isoformat()}
    return row | {"pnl": trade.pnl, "return_pct": trade.return_pct}


def closed_trades(history: dict[str, list]) -> list[ClosedTrade]:
    names = [field.name for field in dataclasses.fields(ClosedTrade)]
    times = ("entry_time", "exit_time")
    return [
        ClosedTrade(**{n: pd.Timestamp(row[n]) if n in times else row[n] for n in names})
        for row in history["trades"]
    ]


def real_cost(fill: dict[str, Any]) -> float | None:
    """What the fill would have cost at the price seen when the order was really due, in USD.

    Can be negative when the price moved in our favour. None if no price was recorded.
    """
    if not fill.get("seen_price"):
        return None
    sign = 1 if fill["side"] == Side.BUY else -1
    reference = fill["price"] - sign * fill["slippage"] / fill["quantity"]
    return fill["fee"] + sign * fill["quantity"] * (fill["seen_price"] - reference)


def same(a: Any, b: Any) -> bool:
    """Equality that forgives rounding differences between machines."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return a == b


def write_json(path: Path, content: dict[str, Any]) -> None:
    """Write in one step, with one list item per line so that git stores small changes."""

    def lines(value: Any, depth: int) -> str:
        if isinstance(value, dict) and value and depth < 2:
            inner = ",\n".join(f"{json.dumps(k)}: {lines(v, depth + 1)}" for k, v in value.items())
            return f"{{\n{inner}\n}}"
        if isinstance(value, list) and value:
            return "[\n" + ",\n".join(json.dumps(v, allow_nan=False) for v in value) + "\n]"
        return json.dumps(value, allow_nan=False)

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(lines(content, 0) + "\n")
    temporary.replace(path)
