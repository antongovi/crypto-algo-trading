"""The experiment log, research/EXPERIMENTS.md.

Backtests write to it themselves, so a variant can't be tried without being counted.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

LOG = Path("research") / "EXPERIMENTS.md"
NEXT_SECTION = "\n## Holdout evaluations"
COLUMNS = (
    "number", "date", "strategy", "version", "params", "period", "costs", "breaker", "cagr",
    "sharpe", "max_drawdown", "trades", "notes",
)


def log_experiment(
    root: Path, strategy: str, version: str, params: dict[str, Any], period: str, costs: str,
    breaker: bool, metrics: dict[str, Any], today: date, note: str = "",
) -> bool:
    """Add a row. Returns False if this exact experiment is already there."""
    path = root / LOG
    head, separator, tail = path.read_text().partition(NEXT_SECTION)
    if not separator:
        raise ValueError(f"{LOG} has lost its '{NEXT_SECTION.strip()}' section")
    settings = ", ".join(f"{k}={v}" for k, v in sorted(params.items()))
    identity = f"| {strategy} | {version} | {settings} | {period} | {costs} | {'on' if breaker else 'off'} |"
    if identity in head:
        return False
    number = sum(line[:3] == "| E" for line in head.splitlines()) + 1
    sharpe = "n/a" if metrics["sharpe"] is None else f"{metrics['sharpe']:.2f}"
    row = (
        f"| E{number} | {today} {identity} {metrics['cagr']:.1%} | {sharpe} "
        f"| {metrics['max_drawdown']:.1%} | {metrics['trades']} | {note} |\n"
    )
    path.write_text(head.rstrip("\n") + "\n" + row + separator + tail)
    return True


def read_experiments(root: Path) -> list[dict[str, str]]:
    """Every logged experiment, as text fields named by `COLUMNS`."""
    head = (root / LOG).read_text().partition(NEXT_SECTION)[0]
    rows = [line for line in head.splitlines() if line.startswith("| E")]
    return [dict(zip(COLUMNS, (c.strip() for c in row.split("|")[1:-1]))) for row in rows]


def log_holdout(root: Path, strategy: str, version: str, period: str, metrics: dict[str, Any],
                today: date) -> None:
    """Record a look at the holdout, at the end of its table."""
    path = root / LOG
    result = (
        f"return {metrics['total_return']:.1%}, Sharpe {metrics['sharpe'] or 0:.2f}, "
        f"max drawdown {metrics['max_drawdown']:.1%}, {metrics['trades']} trades"
    )
    row = f"| {today} | {strategy} | {version} | {period} | {result} | |\n"
    path.write_text(path.read_text().rstrip("\n") + "\n" + row)
