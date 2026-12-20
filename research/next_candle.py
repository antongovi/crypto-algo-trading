"""Can past candles predict whether the next hour (or day) closes green?

Rules are learned on 2021-2023 and judged on 2024 onwards, which they never saw.
Run from the project folder: .venv/bin/python research/next_candle.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from bot.config import load_config
from bot.data.history import load_history

TRAIN_END, TEST_START = "2024-01-01", "2024-01-01"
COST = 0.002  # a buy and a sale: fee and slippage on each side


def features(bars: pd.DataFrame, btc: pd.DataFrame) -> pd.DataFrame:
    """Only what is known when the candle closes."""
    close, volume = bars["close"], bars["volume"]
    move = close.pct_change()
    volatility = move.rolling(24 * 7).std()
    gains = move.clip(lower=0).rolling(14).mean()
    losses = (-move.clip(upper=0)).rolling(14).mean()
    frame = pd.DataFrame({
        "last_1": move / volatility,
        "last_3": close.pct_change(3) / volatility,
        "last_24": close.pct_change(24) / volatility,
        "last_168": close.pct_change(168) / volatility,
        "range": (bars["high"] - bars["low"]) / close / volatility,
        "upper_wick": (bars["high"] - bars[["open", "close"]].max(axis=1)) / close / volatility,
        "lower_wick": (bars[["open", "close"]].min(axis=1) - bars["low"]) / close / volatility,
        "volume": np.log1p(volume / volume.rolling(24 * 7).mean()),
        "rsi": gains / (gains + losses),
        "vs_day_average": close / close.rolling(24).mean() - 1,
        "btc_last_1": btc["close"].pct_change().reindex(bars.index),
        "hour_sin": np.sin(2 * np.pi * bars.index.hour / 24),
        "hour_cos": np.cos(2 * np.pi * bars.index.hour / 24),
        "weekend": (bars.index.day_of_week >= 5) * 1.0,
    })
    frame["next"] = close.shift(-1) / close - 1  # the candle being predicted
    return frame.replace([np.inf, -np.inf], np.nan).dropna()


def fit(x: np.ndarray, y: np.ndarray, rounds: int = 300) -> np.ndarray:
    """Logistic regression by gradient descent (plain numpy)."""
    x = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(x.shape[1])
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-x @ w))
        w -= 0.5 * x.T @ (p - y) / len(y)
    return w


def predict(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.column_stack([np.ones(len(x)), x]) @ w))


def study(timeframe: str) -> None:
    config = load_config()
    btc = load_history(config, Path("."), "BTC", timeframe)
    frames = []
    for coin in config.universe.coins:
        frame = features(load_history(config, Path("."), coin, timeframe), btc)
        frames.append(frame.assign(coin=coin))
    data = pd.concat(frames)
    data = data[data.index >= "2021-01-01"]
    names = [c for c in data.columns if c not in ("next", "coin")]
    train = data[data.index < TRAIN_END]
    names = [n for n in names if train[n].std() > 0]  # the hour means nothing for daily candles
    train, test = data[data.index < TRAIN_END], data[data.index >= TEST_START]
    mean, std = train[names].mean(), train[names].std()
    scale = lambda part: ((part[names] - mean) / std).clip(-5, 5).to_numpy()
    w = fit(scale(train), (train["next"] > 0).to_numpy(float))
    p = predict(w, scale(test))
    green = test["next"].to_numpy() > 0
    moves = test["next"].to_numpy()

    print(f"\n=== {timeframe} candles, {len(test):,} unseen candles (2024 onwards, 6 coins) ===")
    print(f"green candles overall: {green.mean():.1%}; typical move {np.median(np.abs(moves)):.2%}; "
          f"cost of a round trip {COST:.2%}")
    print(f"model right: {((p > 0.5) == green).mean():.1%} of the time (always guessing green: {green.mean():.1%})")
    print(f"highest confidence it ever gave: {p.max():.0%}")
    print("when the model said ... it was green ...   average next move   after costs   candles")
    for low, high in ((0.5, 0.52), (0.52, 0.55), (0.55, 0.6), (0.6, 0.7), (0.7, 0.9), (0.9, 1.01)):
        pick = (p >= low) & (p < high)
        if pick.sum() == 0:
            print(f"  {low:.0%}-{min(high, 1):.0%}: never")
            continue
        print(f"  {low:.0%}-{min(high, 1):.0%}:   {green[pick].mean():6.1%}   {moves[pick].mean():+8.3%}"
              f"   {moves[pick].mean() - COST:+8.3%}   {pick.sum():7,}")


if __name__ == "__main__":
    for timeframe in ("1h", "4h", "1d"):
        study(timeframe)
