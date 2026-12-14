import json

import pytest

from bot.cli import main


def run(capsys, *argv: str) -> tuple[int, dict]:
    code = main(list(argv))
    return code, json.loads(capsys.readouterr().out)


def test_check_config(root, capsys):
    code, out = run(capsys, "check-config")
    assert code == 0 and out["ok"]
    assert out["strategies"]["trend_4h"] == "paper"


@pytest.mark.parametrize("command", ["dashboard"])
def test_unbuilt_commands_fail_loudly(root, capsys, command):
    code, out = run(capsys, command)
    assert code == 1 and not out["ok"]
    assert "not implemented" in out["error"]


def test_unknown_strategy(root, capsys):
    code, out = run(capsys, "backtest", "--strategy", "nope")
    assert code == 1 and "unknown strategy" in out["error"]


def test_broken_config_is_reported(edit, capsys):
    edit("risk.yaml", "max_drawdown_halt: 0.30", "max_drawdown_halt: 30")
    code, out = run(capsys, "check-config")
    assert code == 1 and "max_drawdown_halt" in out["error"]


def test_paper_run_marks_problems_it_already_reported(root, capsys, monkeypatch):
    monkeypatch.setattr("bot.cli.Runner.run", lambda *args: {"errors": ["BTC: no data"]})
    code, out = run(capsys, "paper-run")
    assert code == 3 and out["error"] == "BTC: no data"
