import dataclasses

import numpy as np
import pandas as pd
import pytest

from bot.config import Mode, load_config
from bot.engine.broker import MarketRules, PaperBroker
from bot.engine.orders import Fill, Order, Side
from bot.engine.portfolio import Portfolio
from bot.engine.risk import PortfolioLimits, RiskManager

NOW = pd.Timestamp("2024-01-01", tz="UTC")


def order(side=Side.BUY, id_="1", **size):
    return Order(id_, "BTC", side, NOW, "test", **size)


def funded(cash=100.0):
    portfolio = Portfolio()
    portfolio.deposit(cash)
    return portfolio


def test_duplicate_submission_is_ignored():
    broker = PaperBroker(0, 0, {"BTC": MarketRules(10)})
    broker.submit([order(spend=20)])
    broker.submit([order(spend=20)])
    assert len(broker.collect(NOW, {"BTC": 10.0}, funded())) == 1


def test_quantity_respects_exchange_step_and_cash():
    broker = PaperBroker(0.01, 0, {"BTC": MarketRules(10, quantity_step=0.5)})
    broker.submit([order(spend=500)])
    (fill,) = broker.collect(NOW, {"BTC": 9.0}, funded())
    assert fill.quantity == 11.0  # 100 / 1.01 / 9 = 11.001
    assert MarketRules(0, 0.1).round_down(0.3) == pytest.approx(0.3)


def test_partial_fills_build_and_close_one_trade():
    portfolio = funded()
    for quantity in (2.0, 3.0):
        fill = Fill(order(spend=50), NOW, quantity, 10.0, fee=0.1, slippage=0.0)
        assert portfolio.apply(fill) is None
    assert portfolio.positions["BTC"].quantity == 5 and portfolio.cash == pytest.approx(49.8)
    sell = order(Side.SELL, quantity=5.0)
    assert portfolio.apply(Fill(sell, NOW, 4.0, 12.0, fee=0.1, slippage=0.0)) is None
    trade = portfolio.apply(Fill(sell, NOW, 1.0, 12.0, fee=0.1, slippage=0.0))
    assert trade.pnl == pytest.approx(5 * 2 - 0.4)
    assert portfolio.positions == {} and portfolio.cash == pytest.approx(109.6)


def test_portfolio_refuses_impossible_fills():
    with pytest.raises(ValueError, match="available"):
        funded().apply(Fill(order(), NOW, 20.0, 10.0, fee=0, slippage=0))
    with pytest.raises(ValueError, match="isn't held"):
        funded().apply(Fill(order(Side.SELL), NOW, 1.0, 10.0, fee=0, slippage=0))


def test_dollar_cap_and_whitelist(root):
    risk = load_config().risk
    make = lambda mode: RiskManager(risk, PortfolioLimits(4, 1.0), ("BTC",), mode)
    big = order(spend=150)
    assert make(Mode.PAPER).check(big, equity=1000) is None  # paper: percentage limit only
    for mode in (Mode.DRY_RUN, Mode.LIVE):
        assert "$150.00" in make(mode).check(big, equity=1000)
    assert "allowed list" in make(Mode.PAPER).check(dataclasses.replace(big, coin="SCAM"), 1000)


def test_spending_everything_works_at_any_account_size():
    """Rounding must not make a fully invested account look a hair short of cash."""
    rng = np.random.default_rng(0)
    for cash, price in zip(10 ** rng.uniform(1.1, 8, 5000), 10 ** rng.uniform(-3, 5, 5000)):
        broker = PaperBroker(0.0005, 0.0005, {"BTC": MarketRules(10)})
        broker.submit([order(spend=cash)])
        portfolio = funded(cash)
        (fill,) = broker.collect(NOW, {"BTC": price}, portfolio)
        portfolio.apply(fill)
        assert portfolio.cash >= 0
