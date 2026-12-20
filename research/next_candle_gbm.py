"""Like next_candle.py, with a stronger model (LightGBM) and more information per candle.

Learn on 2021-2022, choose settings on 2023, judge once on 2024 onwards.
Trades hold while the signal lasts, so costs are paid only when a position changes.
Run from the project folder: .venv/bin/python research/next_candle_gbm.py
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from bot.config import load_config
from bot.data.history import load_history

TRAIN_END, VALID_END = "2023-01-01", "2024-01-01"
COST = 0.002  # a buy and a sale together
THRESHOLDS = np.round(np.arange(0.50, 0.81, 0.02), 2)


def coin_features(bars: pd.DataFrame, per_day: int) -> pd.DataFrame:
    close, volume = bars["close"], bars["volume"]
    move = close.pct_change()
    week = 7 * per_day
    volatility = move.rolling(week).std()
    f = {f"ret_{n}": close.pct_change(n) / volatility for n in (1, 2, 3, 6, 12, 24, 48, week)}
    f |= {
        "vol_ratio": move.rolling(per_day).std() / volatility,
        "volatility": volatility,
        "range": (bars["high"] - bars["low"]) / close / volatility,
        "body": (close - bars["open"]) / close / volatility,
        "upper_wick": (bars["high"] - bars[["open", "close"]].max(axis=1)) / close / volatility,
        "lower_wick": (bars[["open", "close"]].min(axis=1) - bars["low"]) / close / volatility,
        "volume_1": np.log1p(volume / volume.rolling(week).mean()),
        "volume_day": np.log1p(volume.rolling(per_day).mean() / volume.rolling(week).mean()),
        "rsi": move.clip(lower=0).rolling(14).mean() / move.abs().rolling(14).mean(),
        "vs_day_avg": close / close.rolling(per_day).mean() - 1,
        "vs_week_avg": close / close.rolling(week).mean() - 1,
        "vs_month_high": close / close.rolling(30 * per_day).max() - 1,
        "next": close.shift(-1) / close - 1,
    }
    return pd.DataFrame(f)


def dataset(timeframe: str) -> pd.DataFrame:
    config = load_config()
    per_day = {"1h": 24, "4h": 6, "1d": 1}[timeframe]
    frames = {c: coin_features(load_history(config, Path("."), c, timeframe), per_day)
              for c in config.universe.coins}
    # What the whole market and BTC just did, known at the same close.
    market = pd.DataFrame({c: f["ret_1"] for c, f in frames.items()})
    btc = frames["BTC"]
    rows = []
    for number, (coin, f) in enumerate(frames.items()):
        f = f.assign(
            coin=number,
            market_1=market.mean(axis=1), market_spread=market.std(axis=1),
            rank_1=market.rank(axis=1, pct=True)[coin],
            btc_1=btc["ret_1"], btc_24=btc[f"ret_{min(24, 7 * per_day)}"], btc_week=btc[f"ret_{7 * per_day}"],
            hour=f.index.hour, weekday=f.index.day_of_week,
        )
        rows.append(f)
    data = pd.concat(rows).replace([np.inf, -np.inf], np.nan).dropna(subset=["next"])
    return data[data.index >= "2021-01-01"].sort_index()


def trade(part: pd.DataFrame, p: np.ndarray, threshold: float) -> dict[str, float]:
    """Hold a coin for each candle the model is confident about; equal share per coin."""
    frame = part[["coin", "next"]].assign(on=(p >= threshold) * 1.0)
    results = []
    for _, one in frame.groupby("coin"):
        changes = one["on"].diff().abs().fillna(one["on"])
        results.append(one["on"] * one["next"] - changes * COST / 2)
        results[-1].name = None
    daily = pd.concat(results, axis=1).fillna(0).mean(axis=1)
    held = pd.concat([g["next"] for _, g in frame.groupby("coin")], axis=1).fillna(0).mean(axis=1)
    entries = (frame.groupby("coin")["on"].diff() == 1).sum()
    return {
        "total": float((1 + daily).prod() - 1), "hold_all": float((1 + held).prod() - 1),
        "time_in": float(frame["on"].mean()), "entries": int(entries),
    }


def study(timeframe: str) -> None:
    data = dataset(timeframe)
    names = [c for c in data.columns if c != "next"]
    train = data[data.index < TRAIN_END]
    valid = data[(data.index >= TRAIN_END) & (data.index < VALID_END)]
    test = data[data.index >= VALID_END]
    params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=500,
                  feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10,
                  verbose=-1, seed=1)
    model = lgb.train(
        params, lgb.Dataset(train[names], train["next"] > 0, categorical_feature=["coin"]),
        2000, valid_sets=[lgb.Dataset(valid[names], valid["next"] > 0, categorical_feature=["coin"])],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    p_valid, p_test = model.predict(valid[names]), model.predict(test[names])
    # The threshold is picked on 2023 only.
    scores = {t: trade(valid, p_valid, t) for t in THRESHOLDS}
    best = max(scores, key=lambda t: scores[t]["total"])
    green = test["next"].to_numpy() > 0

    print(f"\n=== {timeframe}: {model.best_iteration} trees; unseen: {len(test):,} candles ===")
    print(f"right {((p_test > 0.5) == green).mean():.1%} of the time (always green: {green.mean():.1%}); "
          f"highest confidence {p_test.max():.0%}")
    for low, high in ((0.55, 0.6), (0.6, 0.7), (0.7, 1.01)):
        pick = (p_test >= low) & (p_test < high)
        if pick.any():
            print(f"  said {low:.0%}-{min(high, 1):.0%}: green {green[pick].mean():.1%}, "
                  f"average move {test['next'][pick].mean():+.3%}, {pick.sum():,} candles")
    v, r = scores[best], trade(test, p_test, best)
    print(f"2023 (used to choose): buy above {best:.0%} -> {v['total']:+.0%} vs holding {v['hold_all']:+.0%}")
    print(f"2024+ (unseen):        buy above {best:.0%} -> {r['total']:+.0%} vs holding {r['hold_all']:+.0%}; "
          f"in the market {r['time_in']:.0%} of the time, {r['entries']:,} buys")
    global COST
    saved, COST = COST, 0.0
    free = trade(test, p_test, best)
    COST = saved
    print(f"                       same trades without any fees: {free['total']:+.0%}")
    top = sorted(zip(model.feature_importance("gain"), names), reverse=True)[:5]
    print("  most used:", ", ".join(n for _, n in top))


if __name__ == "__main__":
    for timeframe in ("1h", "4h", "1d"):
        study(timeframe)
