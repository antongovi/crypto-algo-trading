import pytest

from bot.config import ConfigError, Mode, load_config
from bot.strategies.registry import STRATEGIES


def test_shipped_config_matches_spec(root):
    config = load_config()
    assert set(config.strategies) == set(STRATEGIES)
    assert len(config.universe.coins) == 6
    assert config.universe.execution.quote == "USDC"
    assert config.costs.taker_fee == 0.0005
    assert config.costs.slippage == 0.0005
    assert config.costs.min_order_notional_usd == 10
    assert config.account.initial_cash_usd == 100
    assert not config.account.deposits.enabled
    assert config.risk.max_drawdown_halt == 0.30


def test_shipped_strategies_are_all_paper(root):
    """v1 tripwire: nothing but paper mode may be committed. Anton removes this for v2."""
    assert {s.mode for s in load_config().strategies.values()} == {Mode.PAPER}


def test_mode_defaults_to_paper(edit):
    edit("strategies/trend_4h.yaml", "mode: paper", "# mode left out")
    assert load_config().strategies["trend_4h"].mode is Mode.PAPER


def test_gate_covers_every_strategy(root):
    config = load_config()
    minimums = config.promotion_gate["minimum_evidence"]["min_closed_trades"]
    assert set(minimums) == set(config.strategies)


def test_in_sample_ends_before_holdout_starts(root):
    periods = load_config().validation
    assert periods["in_sample"]["end"] < periods["holdout"]["start"]


def test_cost_profile_override(root):
    assert load_config(cost_profile="okx_eea").costs.taker_fee == 0.002
    with pytest.raises(ConfigError, match="unknown cost profile"):
        load_config(cost_profile="nope")


@pytest.mark.parametrize(
    ("file", "old", "new", "message"),
    [
        ("strategies/trend_4h.yaml", "mode: paper", "mode: LIVE!", "mode must be"),
        ("strategies/trend_4h.yaml", "name: trend_4h", "name: other", "must match"),
        ("strategies/trend_4h.yaml", "max_exposure: 1.0", "max_exposure: 2.0", "max_exposure"),
        ("strategies/trend_4h.yaml", "max_positions: 4", "max_positions: 2.5", "whole number"),
        ("risk.yaml", "max_drawdown_halt:", "max_drawdwn_halt:", "missing"),
        ("risk.yaml", "trading_enabled: true", "trading_enabled: 1", "true or false"),
        ("risk.yaml", "max_orders_per_hour: 20", "max_orders_per_hour: .nan", "max_orders"),
        ("risk.yaml", "hard_limits:", "extra: 1\nhard_limits:", "unknown"),
        ("costs.yaml", "taker_fee: 0.0005", "taker_fee: 0.05", "taker_fee"),
    ],
)
def test_bad_config_is_rejected(edit, file, old, new, message):
    edit(file, old, new)
    with pytest.raises(ConfigError, match=message):
        load_config()
