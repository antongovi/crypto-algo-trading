# Experiment log

Every variant and parameter set tried gets a row here, including the failures. `bot backtest`
adds them by itself. The number of different parameter sets feeds the deflated Sharpe ratio, so
leaving one out makes results look better than they are.

"Breaker" is the 30% drawdown stop, which nobody resets during a backtest.

Plan written on 2026-12-14, before running any of it. Three ideas, one version each, no tuning
afterwards: `squeeze_1d` (breakout after a quiet period, textbook Bollinger settings), `volmom_1d`
(28-day momentum bought only on rising volume), and `blend` (half in `ensemble_1d`, half in
`rotation_1d`, nothing new to set). An idea counts as better only if it beats the current two and
holds up against the S&P 500. Caution: the 2019-2026 period was already known when these were
chosen, so "unseen" results are weaker evidence here than for the earlier strategies.

Outcome: none of the three is better. `squeeze_1d` is rejected (its timing is no better than
random). `volmom_1d` did much worse on unseen data (+11% since 2024). `blend` returned the same as
the S&P 500 since 2024 (+53%) with a slightly deeper worst drop, and scrambled prices match it 9.8%
of the time (`research/blend.py`). Paper trading keeps `ensemble_1d` and `rotation_1d`.

2026-12-15, study only (no strategy): can candles predict the colour of the next 1h, 4h or 1d
candle? `research/next_candle.py`, one logistic model on 14 candle features, learned on 2021-2023
and judged on 2024 onwards. Right 52.6% (1h), 52.2% (4h), 49.8% (1d) of the time, against about
50% for always guessing green. It was never 90% sure. The average move it caught was smaller than
the 0.2% cost of a round trip, except in a few hundred candles, too few to trust.

2026-12-15, same question with LightGBM and about 40 inputs (`research/next_candle_gbm.py`):
learned on 2021-2022, buy threshold chosen on 2023, judged once on 2024 onwards. Right 52.7%
(1h), 52.5% (4h), 52.2% (1d); never more than 67% sure. Trading it on 2024 onwards: -4% (1h),
-21% (4h), -35% (1d) after costs, against -22% to -27% for holding the six coins. Without any
fees the same trades made +3%, +20% and +3%: the small pattern is real but smaller than costs.

| # | Date | Strategy | Version | Params | Period | Costs | Breaker | CAGR | Sharpe | Max DD | Trades | Notes |
|---|------|----------|---------|--------|--------|-------|---------|------|--------|--------|--------|-------|
| E1 | 2026-12-13 | meanrev_1h | v1 | atr_period=14, atr_stop_mult=2.5, bb_period=20, bb_std=2.5, entry=either, position_pct=0.25, regime_sma_days=200, rsi_entry=10, rsi_period=2, time_stop_hours=48 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | on | -3.5% | -0.04 | -31.5% | 264 |  |
| E2 | 2026-12-13 | rotation_1d | v1 | min_momentum=0.0, momentum_days=45, rank_buffer=1, rebalance_band=0.1, top_n=3, volatility_days=45 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | on | 77.3% | 1.45 | -40.6% | 13 |  |
| E3 | 2026-12-13 | trend_4h | v1 | atr_period=14, atr_stop_mult=3.0, donchian_entry=20, donchian_exit=10, ema_period=100, max_position_pct=0.35, risk_per_trade=0.02 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | on | 32.4% | 1.10 | -30.4% | 165 |  |
| E4 | 2026-12-13 | meanrev_1h | v1 | atr_period=14, atr_stop_mult=2.5, bb_period=20, bb_std=2.5, entry=either, position_pct=0.25, regime_sma_days=200, rsi_entry=10, rsi_period=2, time_stop_hours=48 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | -23.8% | -0.47 | -71.2% | 2365 |  |
| E5 | 2026-12-13 | rotation_1d | v1 | min_momentum=0.0, momentum_days=45, rank_buffer=1, rebalance_band=0.1, top_n=3, volatility_days=45 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 139.2% | 1.59 | -56.1% | 131 |  |
| E6 | 2026-12-13 | trend_4h | v1 | atr_period=14, atr_stop_mult=3.0, donchian_entry=20, donchian_exit=10, ema_period=100, max_position_pct=0.35, risk_per_trade=0.02 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 39.6% | 1.01 | -44.9% | 418 |  |
| E7 | 2026-12-13 | meanrev_1h | v1 | atr_period=14, atr_stop_mult=2.5, bb_period=20, bb_std=2.5, entry=either, position_pct=0.25, regime_sma_days=200, rsi_entry=10, rsi_period=2, time_stop_hours=48 | 2021-01-01 to 2023-12-31 | bitvavo_eur | on | -6.3% | -0.22 | -31.0% | 247 |  |
| E8 | 2026-12-13 | rotation_1d | v1 | min_momentum=0.0, momentum_days=45, rank_buffer=1, rebalance_band=0.1, top_n=3, volatility_days=45 | 2021-01-01 to 2023-12-31 | bitvavo_eur | on | 76.2% | 1.44 | -40.9% | 13 |  |
| E9 | 2026-12-13 | trend_4h | v1 | atr_period=14, atr_stop_mult=3.0, donchian_entry=20, donchian_exit=10, ema_period=100, max_position_pct=0.35, risk_per_trade=0.02 | 2021-01-01 to 2023-12-31 | bitvavo_eur | on | 27.3% | 0.97 | -31.4% | 163 |  |
| E10 | 2026-12-13 | meanrev_1h | v1 | atr_period=14, atr_stop_mult=2.5, bb_period=20, bb_std=2.5, entry=either, position_pct=0.25, regime_sma_days=200, rsi_entry=10, rsi_period=2, time_stop_hours=48 | 2021-01-01 to 2023-12-31 | bitvavo_eur | off | -30.8% | -0.78 | -77.5% | 793 |  |
| E11 | 2026-12-13 | rotation_1d | v1 | min_momentum=0.0, momentum_days=45, rank_buffer=1, rebalance_band=0.1, top_n=3, volatility_days=45 | 2021-01-01 to 2023-12-31 | bitvavo_eur | off | 125.6% | 1.51 | -60.5% | 131 |  |
| E12 | 2026-12-13 | trend_4h | v1 | atr_period=14, atr_stop_mult=3.0, donchian_entry=20, donchian_exit=10, ema_period=100, max_position_pct=0.35, risk_per_trade=0.02 | 2021-01-01 to 2023-12-31 | bitvavo_eur | off | 22.0% | 0.68 | -58.3% | 415 |  |
| E13 | 2026-12-13 | meanrev_1h | v1 | atr_period=14, atr_stop_mult=2.5, bb_period=20, bb_std=2.5, entry=either, position_pct=0.25, regime_sma_days=200, rsi_entry=10, rsi_period=2, time_stop_hours=48 | 2021-01-01 to 2023-12-31 | kraken | on | -10.8% | -0.69 | -33.9% | 101 |  |
| E14 | 2026-12-13 | rotation_1d | v1 | min_momentum=0.0, momentum_days=45, rank_buffer=1, rebalance_band=0.1, top_n=3, volatility_days=45 | 2021-01-01 to 2023-12-31 | kraken | on | 73.2% | 1.41 | -41.6% | 13 |  |
| E15 | 2026-12-13 | trend_4h | v1 | atr_period=14, atr_stop_mult=3.0, donchian_entry=20, donchian_exit=10, ema_period=100, max_position_pct=0.35, risk_per_trade=0.02 | 2021-01-01 to 2023-12-31 | kraken | on | 23.3% | 0.94 | -30.5% | 102 |  |
| E16 | 2026-12-13 | meanrev_1h | v1 | atr_period=14, atr_stop_mult=2.5, bb_period=20, bb_std=2.5, entry=either, position_pct=0.25, regime_sma_days=200, rsi_entry=10, rsi_period=2, time_stop_hours=48 | 2021-01-01 to 2023-12-31 | kraken | off | -26.2% | -1.30 | -66.0% | 257 |  |
| E17 | 2026-12-13 | rotation_1d | v1 | min_momentum=0.0, momentum_days=45, rank_buffer=1, rebalance_band=0.1, top_n=3, volatility_days=45 | 2021-01-01 to 2023-12-31 | kraken | off | 92.3% | 1.28 | -71.5% | 131 |  |
| E18 | 2026-12-13 | trend_4h | v1 | atr_period=14, atr_stop_mult=3.0, donchian_entry=20, donchian_exit=10, ema_period=100, max_position_pct=0.35, risk_per_trade=0.02 | 2021-01-01 to 2023-12-31 | kraken | off | -13.3% | -0.14 | -81.8% | 405 |  |
| E19 | 2026-12-13 | meanrev_1h | v1 | atr_period=14, atr_stop_mult=2.5, bb_period=20, bb_std=2.5, entry=bollinger, position_pct=0.25, regime_sma_days=200, rsi_entry=10, rsi_period=2, time_stop_hours=48 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 6.1% | 0.38 | -38.6% | 889 | variant: Bollinger entries only |
| E20 | 2026-12-13 | meanrev_1h | v1 | atr_period=14, atr_stop_mult=4.0, bb_period=20, bb_std=2.5, entry=bollinger, position_pct=0.25, regime_sma_days=200, rsi_entry=10, rsi_period=2, time_stop_hours=48 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 5.7% | 0.36 | -39.4% | 837 | variant: Bollinger only, stop 4 ATR |
| E21 | 2026-12-13 | trend_4h | v1 | atr_period=14, atr_stop_mult=3.0, donchian_entry=55, donchian_exit=20, ema_period=100, max_position_pct=0.35, risk_per_trade=0.02 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 48.2% | 1.23 | -46.9% | 274 | variant: slower 55/20 breakout |
| E22 | 2026-12-13 | trend_4h | v1 | atr_period=14, atr_stop_mult=4.5, donchian_entry=55, donchian_exit=20, ema_period=100, max_position_pct=0.35, risk_per_trade=0.02 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 35.6% | 1.20 | -33.2% | 213 | variant: slower 55/20, stop 4.5 ATR |
| E23 | 2026-12-13 | rotation_1d | v2 | invested=1.0, min_momentum=0.0, momentum_days=45, rank_buffer=1, rebalance_band=0.1, regime_sma_days=0, top_n=3, volatility_days=45 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 139.2% | 1.59 | -56.1% | 131 | same as v1 (new settings off) |
| E24 | 2026-12-13 | rotation_1d | v2 | invested=0.5, min_momentum=0.0, momentum_days=45, rank_buffer=1, rebalance_band=0.1, regime_sma_days=0, top_n=3, volatility_days=45 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 73.4% | 1.64 | -33.3% | 131 | variant: half invested |
| E25 | 2026-12-13 | rotation_1d | v2 | invested=1.0, min_momentum=0.0, momentum_days=45, rank_buffer=1, rebalance_band=0.1, regime_sma_days=200, top_n=3, volatility_days=45 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 145.4% | 1.83 | -44.9% | 69 | variant: BTC 200-day filter |
| E26 | 2026-12-13 | rotation_1d | v2 | invested=0.5, min_momentum=0.0, momentum_days=45, rank_buffer=1, rebalance_band=0.1, regime_sma_days=200, top_n=3, volatility_days=45 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 69.9% | 1.80 | -26.1% | 69 | variant: half invested and BTC filter |
| E27 | 2026-12-13 | rotation_1d | v2 | invested=0.5, min_momentum=0.0, momentum_days=45, rank_buffer=1, rebalance_band=0.1, regime_sma_days=200, top_n=3, volatility_days=45 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | on | 69.9% | 1.80 | -26.1% | 69 | validated |
| E28 | 2026-12-13 | trend_4h | v2 | atr_period=14, atr_stop_mult=3.0, donchian_entry=55, donchian_exit=20, ema_period=100, max_position_pct=0.35, risk_per_trade=0.02 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | on | 46.9% | 1.41 | -31.8% | 155 | validated |
| E29 | 2026-12-13 | trend_4h | v2 | atr_period=14, atr_stop_mult=3.0, donchian_entry=55, donchian_exit=20, ema_period=100, max_position_pct=0.35, risk_per_trade=0.02 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 48.2% | 1.23 | -46.9% | 274 | validated |
| E30 | 2026-12-13 | meanrev_1h | v2 | atr_period=14, atr_stop_mult=2.5, bb_period=20, bb_std=2.5, entry=bollinger, position_pct=0.25, regime_sma_days=200, rsi_entry=10, rsi_period=2, time_stop_hours=48 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | on | 5.7% | 0.41 | -30.1% | 239 | validated |
| E31 | 2026-12-13 | meanrev_1h | v2 | atr_period=14, atr_stop_mult=2.5, bb_period=20, bb_std=2.5, entry=bollinger, position_pct=0.25, regime_sma_days=200, rsi_entry=10, rsi_period=2, time_stop_hours=48 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 6.1% | 0.38 | -38.6% | 889 | validated |
| E32 | 2026-12-13 | ensemble_1d | v1 | max_coins=3, rebalance_band=0.1, speed=1.0, target_volatility=0.4, volatility_days=90 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | on | 17.3% | 1.03 | -19.5% | 28 | validated |
| E33 | 2026-12-13 | ensemble_1d | v1 | max_coins=3, rebalance_band=0.1, speed=1.0, target_volatility=0.4, volatility_days=90 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 17.3% | 1.03 | -19.5% | 28 | validated |
| E34 | 2026-12-13 | tsmom_1d | v1 | hold_days=5, momentum_days=28 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | on | 119.0% | 1.51 | -44.3% | 23 | validated |
| E35 | 2026-12-13 | tsmom_1d | v1 | hold_days=5, momentum_days=28 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 187.4% | 1.73 | -52.9% | 180 | validated |
| E36 | 2026-12-13 | slowtrend_1d | v1 | average_days=100, band=0.02 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | on | 114.1% | 1.35 | -64.2% | 7 | validated |
| E37 | 2026-12-13 | slowtrend_1d | v1 | average_days=100, band=0.02 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 139.7% | 1.42 | -74.2% | 76 | validated |
| E38 | 2026-12-13 | pullback_1d | v1 | exit_days=5, max_days=10, position_pct=0.25, rsi_entry=10, rsi_period=2, trend_days=200 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | on | 36.1% | 0.69 | -25.4% | 130 | validated |
| E39 | 2026-12-13 | pullback_1d | v1 | exit_days=5, max_days=10, position_pct=0.25, rsi_entry=10, rsi_period=2, trend_days=200 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 36.1% | 0.69 | -25.4% | 130 | validated |
| E40 | 2026-12-14 | squeeze_1d | v1 | band_days=20, band_width=2.0, position_pct=0.25, quiet_days=180, quiet_share=0.25 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | on | 20.9% | 0.87 | -32.8% | 30 | validated |
| E41 | 2026-12-14 | squeeze_1d | v1 | band_days=20, band_width=2.0, position_pct=0.25, quiet_days=180, quiet_share=0.25 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 25.7% | 0.86 | -39.1% | 63 | validated |
| E42 | 2026-12-14 | volmom_1d | v1 | momentum_days=28, volume_base_days=90, volume_days=28 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | on | 54.7% | 1.01 | -38.6% | 14 | validated |
| E43 | 2026-12-14 | volmom_1d | v1 | momentum_days=28, volume_base_days=90, volume_days=28 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 82.3% | 1.22 | -50.5% | 108 | validated |
| E44 | 2026-12-14 | blend | v1 | ensemble_1d=0.5, rotation_1d=0.5 | 2021-01-01 to 2023-12-31 | bitvavo_usdc | off | 48.3% | 1.68 | -21.1% | - | half in each, from their validated runs |

## Holdout evaluations

The holdout (2024-01-01 onwards) is evaluated once per frozen version. Every look is recorded here.

| Date | Strategy | Version | Period | Result | Notes |
|------|----------|---------|--------|--------|-------|
| 2026-12-13 | rotation_1d | v2 | 2024-01-01 to 2026-12-12 | return 46.7%, Sharpe 0.62, max drawdown -25.9%, 96 trades | |
| 2026-12-13 | trend_4h | v2 | 2024-01-01 to 2026-12-12 | return 17.8%, Sharpe 0.33, max drawdown -32.7%, 217 trades | |
| 2026-12-13 | meanrev_1h | v2 | 2024-01-01 to 2026-12-12 | return -33.5%, Sharpe -0.57, max drawdown -42.1%, 1062 trades | |
| 2026-12-13 | ensemble_1d | v1 | 2019-01-01 to 2020-12-31 | return 90.4%, Sharpe 1.60, max drawdown -15.6%, 20 trades | |
| 2026-12-13 | tsmom_1d | v1 | 2019-01-01 to 2020-12-31 | return 452.6%, Sharpe 1.74, max drawdown -42.8%, 78 trades | |
| 2026-12-13 | slowtrend_1d | v1 | 2019-01-01 to 2020-12-31 | return 262.4%, Sharpe 1.39, max drawdown -45.8%, 23 trades | |
| 2026-12-13 | pullback_1d | v1 | 2019-01-01 to 2020-12-31 | return 2.5%, Sharpe 0.17, max drawdown -23.1%, 62 trades | |
| 2026-12-13 | rotation_1d | v2 | 2019-01-01 to 2020-12-31 | return 150.8%, Sharpe 1.70, max drawdown -21.8%, 35 trades | |
| 2026-12-13 | trend_4h | v2 | 2019-01-01 to 2020-12-31 | return 245.3%, Sharpe 1.82, max drawdown -19.3%, 133 trades | |
| 2026-12-13 | ensemble_1d | v1 | 2024-01-01 to 2026-12-12 | return 59.6%, Sharpe 0.85, max drawdown -17.6%, 50 trades | |
| 2026-12-13 | tsmom_1d | v1 | 2024-01-01 to 2026-12-12 | return 23.3%, Sharpe 0.38, max drawdown -52.9%, 214 trades | |
| 2026-12-13 | slowtrend_1d | v1 | 2024-01-01 to 2026-12-12 | return 58.1%, Sharpe 0.58, max drawdown -38.6%, 69 trades | |
| 2026-12-13 | pullback_1d | v1 | 2024-01-01 to 2026-12-12 | return 12.6%, Sharpe 0.30, max drawdown -19.8%, 127 trades | |
| 2026-12-14 | squeeze_1d | v1 | 2024-01-01 to 2026-12-12 | return 63.1%, Sharpe 0.74, max drawdown -33.3%, 70 trades | |
| 2026-12-14 | squeeze_1d | v1 | 2019-01-01 to 2020-12-31 | return 241.4%, Sharpe 1.80, max drawdown -23.0%, 38 trades | |
| 2026-12-14 | volmom_1d | v1 | 2024-01-01 to 2026-12-12 | return 11.1%, Sharpe 0.27, max drawdown -39.2%, 105 trades | |
| 2026-12-14 | volmom_1d | v1 | 2019-01-01 to 2020-12-31 | return 78.9%, Sharpe 0.87, max drawdown -42.0%, 51 trades | |
