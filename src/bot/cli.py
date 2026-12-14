"""Command line entry point: `python -m bot <command>`.

Every command prints one JSON object to stdout. Exit codes: 0 success, 1 failure, 2 bad usage,
3 a paper run that had problems and already reported them.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import date
from typing import Any

import pandas as pd
import yaml

from bot.config import Config, ConfigError, load_config, project_root
from bot.data import DataError, exchange
from bot.engine.backtest import load_market, run_backtest
from bot.reporting.experiments import log_experiment
from bot.reporting.validation_report import build_report
from bot.runtime.runner import Runner
from bot.runtime.telegram import Telegram
from bot.strategies.registry import BASELINES, create
from bot.validation.suite import evaluate_early, evaluate_holdout, evidence_path
from bot.validation.suite import validate as run_validation


class CommandError(Exception):
    """A command failed for a reason worth showing without a traceback."""


class ReportedError(CommandError):
    """A paper run had problems and has already reported them on Telegram."""


def check_config(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    for name in config.strategies:
        create(config, name)  # checks the strategy's parameters
    return {
        "coins": list(config.universe.coins),
        "strategies": {s.name: s.mode.value for s in config.strategies.values()},
        "trading_enabled": config.risk.trading_enabled,
        "cost_profile": config.costs.profile,
        "taker_fee": config.costs.taker_fee,
    }


def fetch_data(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    from bot.data.history import update_history

    return update_history(config, project_root(), refresh=args.refresh, offline=args.offline)


def backtest(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    in_sample = config.validation["in_sample"]
    start, end = args.start or in_sample["start"], args.end or in_sample["end"]
    if start > end:
        raise CommandError("--start is after --end")
    if end > in_sample["end"]:
        raise CommandError(
            f"--end is after {in_sample['end']}: later data is the holdout, which may only be "
            "looked at once per frozen version, by the validation suite"
        )
    root = project_root()
    names = [*config.strategies, *BASELINES] if args.strategy == "all" else [args.strategy]
    if args.set and (len(names) > 1 or names[0] in BASELINES):
        raise CommandError("--set needs a single strategy")
    changes = dict(_setting(text) for text in args.set)
    results = {}
    for name in names:
        strategy = create(config, name, changes)
        market = load_market(config, root, strategy)
        run = run_backtest(
            config, name, market, start, end, changes, breaker=not args.no_breaker
        )
        results[name] = run.metrics
        if run.engine.risk:
            results[name]["halted"] = run.engine.risk.halted
            log_experiment(
                root, name, config.strategies[name].version, strategy.params,
                f"{start} to {end}", config.costs.profile, not args.no_breaker, run.metrics,
                date.today(), args.note,
            )
    return {"cost_profile": config.costs.profile, "results": results}


def _setting(text: str) -> tuple[str, Any]:
    name, separator, value = text.partition("=")
    if not separator:
        raise CommandError(f"--set expects NAME=VALUE, got '{text}'")
    return name, yaml.safe_load(value)


def validate(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    run = evaluate_holdout if args.holdout else evaluate_early if args.early else run_validation
    evidence = run(config, project_root(), args.strategy, date.today())
    return _report_summary(config, args.strategy, evidence)


def report(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    if args.strategy not in config.strategies:
        raise CommandError(f"unknown strategy '{args.strategy}'; have {list(config.strategies)}")
    path = evidence_path(project_root(), args.strategy, config.strategies[args.strategy].version)
    if not path.is_file():
        raise CommandError(f"run `validate --strategy {args.strategy}` first")
    return _report_summary(config, args.strategy, json.loads(path.read_text()))


def _report_summary(config: Config, name: str, evidence: dict[str, Any]) -> dict[str, Any]:
    output = build_report(evidence_path(project_root(), name, evidence["version"]))
    return {
        "strategy": name,
        "version": evidence["version"],
        "verdict": evidence["verdict"],
        "holdout_used": evidence["holdout"] is not None,
        "checks": {
            c["question"]: ("pass" if c["passed"] else f"fail ({c['level']})") + f": {c['detail']}"
            for c in evidence["checks"]
        },
        "report": str(output.relative_to(project_root())),
    }


def paper_run(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    runner = Runner(
        config, project_root(), exchange.connect(config.universe.live.source),
        Telegram.from_environment(),
    )
    result = runner.run(pd.Timestamp.now(tz="UTC"), args.reset_breaker)
    if result["errors"]:
        raise ReportedError("; ".join(result["errors"]))
    return result


def _planned(phase: int) -> Callable[[Config, argparse.Namespace], dict[str, Any]]:
    def command(config: Config, args: argparse.Namespace) -> dict[str, Any]:
        raise CommandError(f"not implemented yet (phase {phase})")

    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bot", description="Crypto paper-trading system")
    parser.add_argument("--cost-profile", help="profile in costs.yaml to use instead of `active`")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler: Callable, help_text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text)
        command.set_defaults(handler=handler)
        return command

    add("check-config", check_config, "validate every config file")
    fetch = add("fetch-data", fetch_data, "download price history and check its quality")
    how = fetch.add_mutually_exclusive_group()
    how.add_argument("--refresh", action="store_true", help="discard the cache and download again")
    how.add_argument("--offline", action="store_true", help="only re-check the cached data")

    run = add("backtest", backtest, "run strategies over stored history (in-sample only)")
    run.add_argument("--strategy", required=True, help="a strategy, a baseline, or 'all'")
    run.add_argument("--start", type=date.fromisoformat)
    run.add_argument("--end", type=date.fromisoformat)
    run.add_argument("--no-breaker", action="store_true", help="ignore the 30%% drawdown stop")
    run.add_argument(
        "--set", action="append", default=[], metavar="NAME=VALUE", help="try another parameter value"
    )
    run.add_argument("--note", default="", help="why, for the experiment log")

    check = add("validate", validate, "run the validation suite and build its report")
    check.add_argument("--strategy", required=True)
    unseen = check.add_mutually_exclusive_group()
    unseen.add_argument(
        "--early", action="store_true",
        help="evaluate the frozen strategy on 2019-2020; possible only ONCE per version",
    )
    unseen.add_argument(
        "--holdout", action="store_true",
        help="evaluate the frozen strategy on unseen data; possible only ONCE per version",
    )

    rebuild = add("report", report, "rebuild the HTML report from saved evidence")
    rebuild.add_argument("--strategy", required=True)

    paper = add("paper-run", paper_run, "process every newly closed bar in paper mode")
    paper.add_argument(
        "--reset-breaker", metavar="STRATEGY", help="let a strategy buy again after its drawdown stop"
    )
    add("dashboard", _planned(7), "regenerate the dashboard")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(cost_profile=args.cost_profile)
        result = args.handler(config, args)
    except (ConfigError, DataError, CommandError) as exc:
        print(json.dumps({"command": args.command, "ok": False, "error": str(exc)}))
        return 3 if isinstance(exc, ReportedError) else 1
    print(json.dumps({"command": args.command, "ok": True, **result}))
    return 0
