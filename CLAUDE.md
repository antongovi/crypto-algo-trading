# CLAUDE.md — Crypto Quant Paper-Trading System

Context for Claude Code working in this repo. Read this fully before doing anything.

## What this project is

A fully custom, **fully autonomous algorithmic trading system for crypto, trading Anton's own
money**. It researches, backtests and stress-tests systematic strategies, proves them in paper
trading, and then trades the ones that survive live, with no human in the loop day to day,
24/7, with Telegram alerts and a static HTML dashboard.

The owner (Anton) is a senior data scientist: comfortable with Python, pandas, statistics,
SQL. Explain trading concepts when relevant, but don't over-explain stats or code.

## Roadmap

- **v1 (current): research + paper trading.** Build the *whole* system, including the
  live-trading code, but run only in paper mode on live market data. Telegram alerts and the
  dashboard are fully working in v1 so Anton can follow paper trading. Goal: honest evidence
  of whether any strategy has a real edge after costs.
- **v2: live trading, small.** Strategies that pass the promotion gate (below) trade real
  money, starting around $100, with ~$100/month top-ups. Paper trading keeps running in parallel
  for every strategy as a control.
- **v3: scale.** Capital is increased only after live results match paper/backtest
  expectations over a meaningful period.

**Architect everything for v2 from day one.** Live trading should be a new `Broker`
implementation plus a hosting change, not a rewrite. The strategy, portfolio, risk and state
code must be exactly what will run with real money.

## Hard rules (never break these)

1. **Live code is built but locked.** Implement `PaperBroker`, `DryRunLiveBroker` (logs the
   exact orders it *would* send) and `LiveBroker` (real orders via ccxt), all behind one
   `Broker` interface (order types, partial fills, rejections, precision/min-size rules,
   balance reconciliation). Test `LiveBroker` only against a mocked exchange (and the
   exchange's sandbox/testnet if one exists). **Never** use real API keys, create accounts or
   send a real order. `LiveBroker` must refuse to start unless ALL of these locks are open:
   (a) the strategy's config says `mode: live`; (b) env var `LIVE_TRADING_ENABLED=I_UNDERSTAND`
   is set on the host; (c) API key secrets are present; (d) the strategy currently passes the
   promotion gate; (e) the reconciliation check passes. Default for every strategy is
   `mode: paper`. Opening the locks is always Anton's manual action, never Claude's or the bot's.
2. **The LLM is never in the trading path.** The bot is deterministic Python. Claude builds,
   researches and reviews; it does not make trade decisions at runtime.
3. **No look-ahead.** Decisions use only fully closed bars. Orders fill at the **next bar's
   open** plus slippage. Every strategy must pass the look-ahead tests (see Testing).
4. **One engine.** Backtest and paper trading run the *same* strategy and portfolio code. The only
   difference is the data source and the clock. Never fork logic between them.
5. **Never tune on the holdout.** The out-of-sample period is evaluated once per strategy
   version, after parameters are frozen. If it's been looked at, say so in the log.
6. **Log every experiment.** Every variant/parameter set tried goes in
   `research/EXPERIMENTS.md` (date, strategy, params, period, key metrics, verdict). The
   number of variants tried matters for judging overfitting.
7. **Be honest in reports.** If a strategy doesn't beat buy-and-hold after costs, or only
   works in bull markets, say so plainly. A clear "this doesn't work" is a good result.
8. **Secrets** (Telegram token/chat id) live only in GitHub Secrets / local `.env`, never in
   the repo. `.env` is gitignored.

## Market setup

- **Spot, long-only, no leverage** for the core strategies. Cash (USD/USDT) is a valid position.
- **Universe (default, configurable):** BTC, ETH, SOL, XRP, ADA, DOGE. Real orders would go to
  **Bitvavo USDC** pairs (lowest fees; EEA residents can't trade USDT; no AVAX or LINK there).
  Live signals and paper fills use Kraken USD prices; research history uses Binance USDT prices.
  Caveat: picking today's survivors introduces survivorship bias in backtests. Note this in
  reports. Don't add coins just because they did well.
- **Data:**
  - Historical research data: OHLCV via `ccxt` public endpoints and/or Binance's public data
    archive (data.binance.vision). Cache as parquet under `data/` (gitignored, except small
    state). Run on Anton's machine (Spain).
  - Live paper feed on GitHub Actions: GitHub-hosted runners are in the US, and Binance.com
    blocks US IPs. Use an exchange reachable from the US (e.g. Kraken or Coinbase via ccxt).
    Verify reachability in CI. Note: Kraken's public OHLC endpoint returns only the most
    recent ~720 candles, which is fine for live but not for history.
  - Small price differences between exchanges are acceptable for majors; document which source
    each mode uses.
- **Costs (configurable):** the real published entry-tier taker fee of the exchange in use
  (Bitvavo USDC markets: 0.05% per side, checked 2026-12-13), plus estimated slippage of 0.05% per side. See
  `config/costs.yaml`. Re-check before going live.
- **Minimum order size:** default $10 notional (configurable). Orders below it are skipped
  and logged, not rounded up. This matters a lot with $100 accounts.

## Capital and accounting

- Each strategy runs its own isolated paper portfolio, starting with **$100**.
- Support scheduled **deposits** (e.g. +$100 on the 1st of each month, off by default) so
  Anton can simulate his real contribution plan.
- Track performance as **time-weighted return** using unitized NAV (like a fund), so deposits
  don't look like profit. Also show money-weighted P&L in $.
- Track fees and slippage paid separately, and **fees as % of gross profit**.

## Strategies (starting specs; parameters are starting points, not sacred)

All run per-coin on the universe unless noted. Each strategy is a class implementing a common
interface: `generate_signals(closed_bars) -> target positions`, with params in YAML.

### 1. `trend_4h`: fast trend-following (Anton's prior favourite)
- 4h bars. Long when close breaks above the prior N-bar Donchian high (e.g. N=20) AND close
  > EMA(e.g. 100). Exit when close < prior M-bar Donchian low (e.g. M=10) or ATR trailing
  stop (e.g. 3×ATR) hits.
- Sizing: risk-based (risk ~2% of equity per trade using ATR stop distance), capped at
  max ~35% of equity per coin and max K concurrent positions; respect min order size.
- Expect a few trades per week across the universe.

### 2. `meanrev_1h`: mean reversion
- 1h bars. Buy when price is stretched down (e.g. close below lower Bollinger band(20, 2.5)
  or RSI(2) < 10). **Regime filter:** only if BTC daily close > its 200-day SMA (no
  dip-buying in bear markets). Exit on reversion (close > SMA20), time stop (~48h), or hard
  stop-loss (~2.5×ATR).
- Most trades, most fee-sensitive. Report fees as % of gross profit prominently.

### 3. `rotation_1d`: momentum rotation
- Daily bars. Rank universe by risk-adjusted momentum (e.g. 30-60d return / volatility).
  Hold top 3 equally weighted. **Absolute momentum filter:** a coin is only held if its own
  momentum > 0. Otherwise that slot is cash. Rebalance daily at close (next-open fill), with a
  rank buffer to avoid churn.

### 4. `moonshot`: OPTIONAL, high-risk sleeve, paper-only, build only when Anton confirms
- Small fixed budget; e.g. momentum on the most volatile coins, or 2-3× leveraged
  `trend_4h` simulated in paper. Must model liquidation for leverage. Never auto-topped-up.
  Purpose: show how often this blows up.

### Baselines (always reported alongside)
- BTC buy-and-hold, ETH buy-and-hold, equal-weight universe buy-and-hold (monthly
  rebalance), cash, and an S&P 500 ETF (SPY, dividends reinvested; comparison only). Baselines get the same deposits as the strategies so the comparison is fair.

## Validation workflow (run for every strategy version, in this order)

Periods: **design/in-sample = 2021-01-01 → 2023-12-31** (contains bull 2021, bear 2022,
recovery 2023). **Holdout = 2024-01-01 → latest** (bull 2024, choppy 2025). Holdout is
touched once per frozen version.

1. **Entry significance test:** compare the strategy's entry signals vs ≥1,000 random entry
   sets with the same number of trades and the same holding-period distribution. Report the
   p-value. Note that a long-biased entry beats random in bull markets partly just by being
   long, so also run it within bear/choppy sub-periods.
2. **Full backtest with costs** on in-sample. Metrics: CAGR, Sharpe, Sortino, max drawdown,
   Calmar, win rate, avg win/loss, profit factor, trades/week, exposure %, fees % of gross
   profit, per-year and per-regime breakdown.
3. **Monte Carlo: trade order.** Shuffle/bootstrap trades (≥5,000 runs) → distribution of
   max drawdown and final equity. Report 5th/50th/95th percentiles vs the backtest.
4. **Monte Carlo: synthetic candles.** Block bootstrap of returns (preserves volatility
   clustering), ≥500 paths, re-run strategy → Sharpe distribution. Flag if the original
   backtest sits above ~the 75th percentile (likely fitted to the specific path).
5. **Parameter jitter:** perturb each param ±15-25% (grid or random) → heatmaps. Robust =
   plateau; overfit = spike.
6. **Permutation/null test:** run on return-shuffled data → null Sharpe distribution →
   p-value for the real Sharpe.
7. **Multiple-testing awareness:** report number of variants tried (from EXPERIMENTS.md) and
   a deflated Sharpe ratio estimate.
8. **Holdout evaluation (once):** frozen params on 2024 → latest, reported per year.
9. **Verdict:** one of `REJECT` / `NEEDS WORK` / `PAPER-TRADE`, with plain-language reasons.
   A strategy that only makes money in bull years is `NEEDS WORK` at best.

Output: `reports/<strategy>_<version>.html` (self-contained, charts embedded) + summary
row appended to `research/EXPERIMENTS.md`.

## Runtime: v1 = paper trading on GitHub Actions (must also run unchanged in Docker on a VM)

- Workflow runs **hourly** (cron). GitHub may delay scheduled runs; the bot must be
  **idempotent** and handle missed/duplicate runs (process each closed bar exactly once,
  keyed by bar timestamp; catch up on missed bars).
- Each run: fetch latest closed candles → for each strategy whose bar just closed, compute
  signals → PaperBroker fills at next open (on the following run) with fees/slippage → update
  state → regenerate dashboard → commit state + dashboard back to the repo (or a `state`
  branch) → send Telegram messages.
- **State:** JSON/parquet under `state/`, versioned in git (gives a free audit trail).
- **Risk layer (applies in backtest and paper):** per-strategy drawdown circuit breaker
  (e.g. halt new entries at −30% from peak until manual reset), max positions, max exposure,
  global `trading_enabled` kill switch in config.
- **Telegram:** message on every trade (strategy, coin, side, price, size, reason), on errors,
  on circuit-breaker trips, a **daily summary** (08:00 Madrid), and a **weekly summary** (Monday) comparing strategies vs
  baselines.
- Failures must be loud (Telegram + failed workflow), never silent.

## Dashboard

Static HTML generated each run (plotly embedded, no server), published via GitHub Pages
(note: Pages on private repos may require a paid GitHub plan; a public repo is fine since
there are no keys or real money in v1. Before v2, move to a private repo / private hosting).

### Design principles (dashboard AND validation reports)
It should look polished and be understandable at a glance, without losing any of the charts
and tables listed below.
- **Answer-first layout:** the top of the page answers "how are we doing?" in 5 seconds:
  a row of summary cards per strategy (total return, vs BTC, max drawdown, trades this week,
  gate status) with green/amber/red status. Detail goes below, in sections.
- **Plain language:** every chart has a one-line title saying what it shows and a short
  "How to read this" note (collapsible). Metrics have tooltips explaining them in plain
  words (e.g. "Max drawdown: the biggest drop from a peak, the worst pain you'd have felt").
  Each validation report opens with a plain-English verdict paragraph.
- **Consistent visual language:** one fixed color per strategy and per baseline, used
  everywhere; baselines in muted/grey tones so strategies stand out; green = good,
  red = bad, used sparingly.
- Clean, modern look: generous whitespace, a single readable sans-serif font, subtle cards,
  light and dark mode, no chart junk (no 3D, no heavy gridlines).
- **Mobile-friendly:** Anton will mostly check it on his phone. Responsive layout, charts
  readable at phone width, tables scroll horizontally.
- Navigation: tabs or a sticky section menu (Overview · Strategies · Trades · Risk ·
  Validation · Go-live gate). "Last updated" timestamp and bot health always visible.
- Dates/times shown in Europe/Madrid; money in $ with sensible rounding.

Include:
- Equity curves (linear + log) per strategy vs BTC buy-and-hold and equal-weight baseline
- Time-weighted return, $ P&L, deposits
- Drawdown chart + worst 5 drawdown periods
- Monthly returns heatmap
- Trade list + per-coin price chart with entry/exit markers
- Monte Carlo fan chart (from latest validation) with live paper equity overlaid
- **Paper vs backtest expectation:** is live paper performance inside the backtest's
  expected band? Flag when it falls outside. This is the early warning that an edge has decayed.
- Fees as % of gross profit, trades/week, exposure %
- Current market regime indicator (trending / choppy / bear) and per-regime performance
- Side-by-side metrics table for all strategies
- Circuit breaker / kill switch status, last successful run time

## Promotion gate: paper → live (per strategy)

**Both time and thresholds matter.** Thresholds alone can pass on a lucky handful of trades;
time alone says nothing about quality. Be clear in all reporting that ~3 months of paper
trading cannot statistically *prove* an edge. The evidence for the edge comes from the
multi-year backtest + Monte Carlo + holdout. Paper trading proves that (1) the system works
end to end, (2) live behaviour matches the backtest, and (3) the edge hasn't visibly vanished.

A strategy is **READY FOR LIVE** only when ALL of these hold (thresholds live in
`config/promotion_gate.yaml`):

Minimum evidence:
- Validation verdict was `PAPER-TRADE` (in-sample + one-time holdout).
- ≥ 90 days of paper trading AND ≥ a minimum number of closed paper trades:
  50 for `trend_4h` and `meanrev_1h`, 25 for `rotation_1d` (it swaps less often). Both
  conditions must be met; whichever comes later decides.

Performance consistent with the backtest:
- Paper time-weighted return is inside the backtest Monte Carlo 5th–95th percentile band
  for the same horizon.
- Paper max drawdown is not worse than the Monte Carlo 95th-percentile drawdown.
- Net P&L after fees ≥ 0 over the paper period, and the risk-adjusted return (Sharpe)
  is not worse than BTC buy-and-hold over the same period, OR max drawdown is
  materially smaller (≥ 40% smaller) with similar return. A strategy that's just a worse
  version of holding BTC doesn't go live.
- Realised fees + slippage ≤ 1.5× what the backtest modelled.

System reliability:
- Zero unexplained discrepancies between a backtest replay and paper decisions over the
  same bars.
- No unhandled runtime failures and no missed bars left uncaught-up in the last 28 days.

Then:
- The dashboard shows a per-strategy gate checklist (✅/❌ per item, with progress like
  "61/90 days", "34/50 trades"). When a strategy first turns READY FOR LIVE, Telegram
  sends a one-off message with the evidence summary.
- If it later stops passing (e.g. drawdown breaches the band), it drops back to NOT READY
  and Telegram says why. A live strategy that fails the gate is automatically switched to
  `mode: paper` (it closes positions per its normal exit rules, or immediately if a hard
  safety limit was breached) and alerts Anton.
- **Anton decides.** READY FOR LIVE is a recommendation; the bot never promotes a
  strategy itself.

## Going from v1 to v2 (Anton's manual checklist; document it in docs/GO_LIVE.md)
1. A strategy shows READY FOR LIVE.
2. Anton opens an exchange account, completes KYC, deposits the starting capital.
3. Creates a trade-only API key, withdrawals disabled, IP-whitelisted to the VM.
4. Sets up the EU VM, adds secrets, runs the same Docker image there.
5. Runs `dry-run` mode against the real account for 1–2 weeks; checks the would-be orders.
6. Sets `LIVE_TRADING_ENABLED=I_UNDERSTAND` and `mode: live` for that strategy only, with
   a capped allocation.

## v2 live-trading requirements (build all of this in v1, locked; activate only in v2)

- **Exchange:** one that's legally available to a Spain resident and has a good spot API
  (candidates: Kraken, Coinbase, Bitvavo, Binance). Anton chooses. The real fee tier and
  min-order/precision rules replace the v1 defaults.
- **API key hygiene:** trade-only permissions, **withdrawals disabled**, IP-whitelisted
  where possible. Keys are stored only in the host's secret store.
- **Hosting:** GitHub-hosted runners have changing US IPs (no IP whitelisting; some
  exchanges block US). For live trading, run the *same* container on a small EU VM (e.g. a
  free-tier cloud VM or a cheap VPS) with a fixed IP. So the runtime must be host-agnostic:
  a Docker image + one `python -m bot run` command, scheduled by GitHub Actions in v1 and
  cron/systemd in v2.
- **Reconciliation each run:** compare internal state with actual exchange balances and
  open orders; on any mismatch, **halt that strategy and alert**. Never "fix" it by trading.
- **Hard safety limits, independent of strategy code:** max order notional, max daily
  loss per strategy and global, max orders per hour, allowed-symbols whitelist, global kill
  switch (config flag + Telegram command `/halt`). Breaching any limit halts trading and
  alerts.
- **Rollout:** `paper` → `dry-run live` (computes real orders against the real account,
  sends nothing, for ≥ 1-2 weeks) → `live` with a capped allocation.
- **Records:** every real order/fill is logged permanently (needed for Spanish tax
  reporting; every crypto trade, including crypto-to-crypto, is a taxable event).

## Tech stack

Python 3.11+, pandas, numpy, pyarrow, ccxt, pyyaml, plotly, jinja2, requests, pytest.
Ask before adding other dependencies. No heavy frameworks (no Jesse/backtrader/vectorbt). The
engine is ours.

## Suggested layout

```
config/            # universe.yaml, costs.yaml, strategies/*.yaml, paper.yaml
src/bot/
  data/            # fetchers (ccxt, binance archive), cache, quality checks
  engine/          # bar loop, portfolio, PaperBroker, orders, fees, risk layer
  strategies/      # base.py + one file per strategy + baselines
  validation/      # significance, monte_carlo, jitter, permutation, deflated_sharpe
  reporting/       # metrics, html reports, dashboard
  runtime/         # paper runner, state store, telegram
  cli.py           # python -m bot <command>
tests/
research/EXPERIMENTS.md
reports/
state/
site/              # generated dashboard (GitHub Pages)
.github/workflows/ # paper.yml (hourly), tests.yml (on push)
```

CLI (Claude should use these, and read their JSON output):
`python -m bot fetch-data`, `python -m bot backtest --strategy X --start --end`,
`python -m bot validate --strategy X`, `python -m bot paper-run`,
`python -m bot dashboard`, `python -m bot report --strategy X`.
Commands print a compact JSON summary to stdout for easy machine reading.

## Testing requirements

- **Look-ahead test:** for each strategy, signals at time t computed on full data must equal
  signals computed on data truncated at t. Run over many random t.
- **Fill test:** orders never fill at the signal bar's close.
- Accounting tests: cash + positions = equity; fees deducted correctly; min order size
  enforced; deposits don't change NAV per unit.
- Idempotency test: running the paper runner twice on the same bar produces no extra trades.
- Data quality checks: gaps, duplicates, zero/negative prices, outlier candles.
- `pytest` must pass before any phase is reported done. CI runs tests on push.

## How to work

- Build in the phases given in the build prompt; stop after each one with a short summary
  (what was built, test status, anything surprising, what's next) and wait for "continue".
- Prefer simple, readable code over cleverness. Type hints, docstrings on public functions.
- When results look too good, assume a bug first (look-ahead, fees not applied, wrong fill
  price) and check before celebrating.
- Never claim expected returns. Report what the evidence shows, with uncertainty.
