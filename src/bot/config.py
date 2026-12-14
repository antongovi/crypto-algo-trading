"""Load and validate the YAML files in `config/`.

Loading is strict: unknown keys, missing keys and out-of-range values raise `ConfigError`.
With real money, a typo in a risk limit must stop the bot, not be silently ignored.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

TIMEFRAMES = ("1h", "4h", "1d")


class ConfigError(ValueError):
    """The configuration is invalid; the bot must not run."""


class Mode(StrEnum):
    PAPER = "paper"
    DRY_RUN = "dry_run"
    LIVE = "live"


@dataclass(frozen=True)
class DataSource:
    source: str
    quote: str
    fetch_start: date | None = None


@dataclass(frozen=True)
class Universe:
    coins: tuple[str, ...]
    timeframes: tuple[str, ...]
    history: DataSource
    live: DataSource
    execution: DataSource


@dataclass(frozen=True)
class Costs:
    profile: str
    taker_fee: float
    slippage: float
    min_order_notional_usd: float


@dataclass(frozen=True)
class Deposits:
    enabled: bool
    amount_usd: float
    day_of_month: int


@dataclass(frozen=True)
class Account:
    strategies: tuple[str, ...]
    initial_cash_usd: float
    deposits: Deposits
    display_timezone: str
    dashboard_url: str


@dataclass(frozen=True)
class HardLimits:
    max_order_pct_equity: float
    max_order_notional_usd: float
    max_daily_loss_strategy: float
    max_daily_loss_global: float
    max_orders_per_hour: int


@dataclass(frozen=True)
class Risk:
    trading_enabled: bool
    max_drawdown_halt: float
    hard_limits: HardLimits


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    version: str
    mode: Mode
    timeframe: str
    max_positions: int
    max_exposure: float
    params: dict[str, Any]


@dataclass(frozen=True)
class Config:
    universe: Universe
    costs: Costs
    account: Account
    risk: Risk
    strategies: dict[str, StrategyConfig]
    # Read by one module each, which validate their contents when they are built.
    validation: dict[str, Any]
    promotion_gate: dict[str, Any]


def project_root() -> Path:
    """Directory holding `config/`: $BOT_ROOT if set, else the working directory or a parent."""
    if env := os.environ.get("BOT_ROOT"):
        return Path(env)
    cwd = Path.cwd()
    for path in (cwd, *cwd.parents):
        if (path / "config" / "universe.yaml").is_file():
            return path
    raise ConfigError("config/ not found; run from the project folder or set BOT_ROOT")


def load_config(root: Path | None = None, cost_profile: str | None = None) -> Config:
    """Load every config file. `cost_profile` overrides the active profile in costs.yaml."""
    folder = (root or project_root()) / "config"
    strategies: dict[str, StrategyConfig] = {}
    for path in sorted((folder / "strategies").glob("*.yaml")):
        strategy = _strategy(_read(path), path.name)
        if strategy.name != path.stem:
            raise ConfigError(f"{path.name}: name '{strategy.name}' must match the file name")
        strategies[strategy.name] = strategy
    if not strategies:
        raise ConfigError("no strategies found in config/strategies/")

    return Config(
        universe=_universe(_read(folder / "universe.yaml")),
        costs=_costs(_read(folder / "costs.yaml"), cost_profile),
        account=_account(_read(folder / "paper.yaml"), set(strategies)),
        risk=_risk(_read(folder / "risk.yaml")),
        strategies=strategies,
        validation=_read(folder / "validation.yaml"),
        promotion_gate=_read(folder / "promotion_gate.yaml"),
    )


def _read(path: Path) -> dict[str, Any]:
    try:
        content = yaml.safe_load(path.read_text())
    except FileNotFoundError as exc:
        raise ConfigError(f"missing config file: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name}: invalid YAML: {exc}") from exc
    if not isinstance(content, dict):
        raise ConfigError(f"{path.name}: expected a mapping")
    return content


def _keys(raw: Any, required: set[str], where: str, optional: set[str] = frozenset()) -> None:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a mapping")
    if missing := required - raw.keys():
        raise ConfigError(f"{where}: missing {sorted(missing)}")
    if unknown := raw.keys() - required - optional:
        raise ConfigError(f"{where}: unknown {sorted(map(str, unknown))}")


def _number(raw: dict, key: str, where: str, low: float, high: float = float("inf")) -> float:
    value = raw[key]
    # bool is an int subclass, and `low <= nan` is False, so both are rejected here.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ConfigError(f"{where}: {key} must be a number in [{low}, {high}], got {value!r}")
    return float(value)


def _integer(raw: dict, key: str, where: str, low: int, high: float = float("inf")) -> int:
    value = _number(raw, key, where, low, high)
    if not value.is_integer():
        raise ConfigError(f"{where}: {key} must be a whole number, got {value!r}")
    return int(value)


def _boolean(raw: dict, key: str, where: str) -> bool:
    if not isinstance(raw[key], bool):
        raise ConfigError(f"{where}: {key} must be true or false, got {raw[key]!r}")
    return raw[key]


def _universe(raw: dict) -> Universe:
    where = "universe.yaml"
    _keys(raw, {"coins", "timeframes", "history", "live", "execution"}, where)
    for key in ("coins", "timeframes"):
        values = raw[key]
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ConfigError(f"{where}: {key} must be a non-empty list without duplicates")
    if unknown := set(raw["timeframes"]) - set(TIMEFRAMES):
        raise ConfigError(f"{where}: unsupported timeframes {sorted(unknown)}")
    _keys(raw["history"], {"source", "quote", "fetch_start"}, f"{where}: history")
    _keys(raw["live"], {"source", "quote"}, f"{where}: live")
    _keys(raw["execution"], {"source", "quote"}, f"{where}: execution")
    if not isinstance(raw["history"]["fetch_start"], date):
        raise ConfigError(f"{where}: fetch_start must be a date (YYYY-MM-DD)")
    return Universe(
        coins=tuple(raw["coins"]),
        timeframes=tuple(raw["timeframes"]),
        history=DataSource(**raw["history"]),
        live=DataSource(**raw["live"]),
        execution=DataSource(**raw["execution"]),
    )


def _costs(raw: dict, override: str | None) -> Costs:
    where = "costs.yaml"
    _keys(raw, {"active", "profiles", "min_order_notional_usd"}, where)
    name = override or raw["active"]
    if not isinstance(raw["profiles"], dict) or name not in raw["profiles"]:
        raise ConfigError(f"{where}: unknown cost profile '{name}'")
    profile = raw["profiles"][name]
    _keys(profile, {"taker_fee", "slippage"}, f"{where}: {name}")
    return Costs(
        profile=name,
        # Capped at 2% to catch percentages entered as plain numbers (0.05 instead of 0.0005).
        taker_fee=_number(profile, "taker_fee", where, 0, 0.02),
        slippage=_number(profile, "slippage", where, 0, 0.02),
        min_order_notional_usd=_number(raw, "min_order_notional_usd", where, 0),
    )


def _account(raw: dict, strategies: set[str]) -> Account:
    where = "paper.yaml"
    _keys(raw, {"strategies", "initial_cash_usd", "deposits", "display_timezone", "dashboard_url"}, where)
    if unknown := set(raw["strategies"]) - strategies:
        raise ConfigError(f"{where}: no config for strategies {sorted(unknown)}")
    deposits = raw["deposits"]
    _keys(deposits, {"enabled", "amount_usd", "day_of_month"}, f"{where}: deposits")
    return Account(
        strategies=tuple(raw["strategies"]),
        initial_cash_usd=_number(raw, "initial_cash_usd", where, 1),
        deposits=Deposits(
            enabled=_boolean(deposits, "enabled", where),
            amount_usd=_number(deposits, "amount_usd", where, 0),
            day_of_month=_integer(deposits, "day_of_month", where, 1, 28),
        ),
        display_timezone=raw["display_timezone"],
        dashboard_url=raw["dashboard_url"],
    )


def _risk(raw: dict) -> Risk:
    where = "risk.yaml"
    _keys(raw, {"trading_enabled", "max_drawdown_halt", "hard_limits"}, where)
    limits = raw["hard_limits"]
    _keys(limits, set(HardLimits.__dataclass_fields__), f"{where}: hard_limits")
    return Risk(
        trading_enabled=_boolean(raw, "trading_enabled", where),
        max_drawdown_halt=_number(raw, "max_drawdown_halt", where, 0.01, 1),
        hard_limits=HardLimits(
            max_order_pct_equity=_number(limits, "max_order_pct_equity", where, 0.01, 1),
            max_order_notional_usd=_number(limits, "max_order_notional_usd", where, 0),
            max_daily_loss_strategy=_number(limits, "max_daily_loss_strategy", where, 0.01, 1),
            max_daily_loss_global=_number(limits, "max_daily_loss_global", where, 0.01, 1),
            max_orders_per_hour=_integer(limits, "max_orders_per_hour", where, 1),
        ),
    )


def _strategy(raw: dict, where: str) -> StrategyConfig:
    required = set(StrategyConfig.__dataclass_fields__) - {"mode"}
    _keys(raw, required, where, optional={"mode"})
    try:
        mode = Mode(raw.get("mode", Mode.PAPER))
    except ValueError as exc:
        raise ConfigError(f"{where}: mode must be one of {[m.value for m in Mode]}") from exc
    if raw["timeframe"] not in TIMEFRAMES:
        raise ConfigError(f"{where}: timeframe must be one of {TIMEFRAMES}")
    if not isinstance(raw["params"], dict):
        raise ConfigError(f"{where}: params must be a mapping")
    return StrategyConfig(
        name=raw["name"],
        version=raw["version"],
        mode=mode,
        timeframe=raw["timeframe"],
        max_positions=_integer(raw, "max_positions", where, 1),
        # Spot only: exposure above 100% of equity would be leverage.
        max_exposure=_number(raw, "max_exposure", where, 0, 1),
        params=raw["params"],
    )
