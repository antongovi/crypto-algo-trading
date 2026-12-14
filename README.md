# Crypto paper-trading system

Systematic crypto strategies: researched, validated, then run on live market data with
simulated money. Live trading is locked. [CLAUDE.md](CLAUDE.md) is the full spec.

## Setup

Needs Python 3.11 or newer.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -c constraints.txt -e ".[dev]"
pytest
python -m bot fetch-data     # about 5 minutes the first time, then seconds
python -m bot check-config
```

Run `python -m bot --help` for all commands. Each prints one JSON object to stdout and exits
non-zero on failure.

## Running it

GitHub Actions runs `python -m bot paper-run` every hour
([paper.yml](.github/workflows/paper.yml)) and keeps the trading record on the `state` branch.
[docs/SETUP.md](docs/SETUP.md) explains how to switch it on.

Every run also publishes the [dashboard](https://antongovi.github.io/crypto-algo-trading/).

A run can be late, repeated or missed: each closed bar is processed exactly once, and missed ones
are caught up. Exit code 3 means there was a problem that Telegram already knows about.

## Layout

| Path | Contents |
|------|----------|
| `config/` | Universe, costs, risk limits, promotion gate, one file per strategy |
| `src/bot/` | The system itself |
| `research/EXPERIMENTS.md` | Log of every variant tried |
| `reports/` | Validation reports |
| `state/` | Paper-trading record, kept on the `state` branch |
| `site/` | Generated dashboard |
| `docs/SETUP.md` | Switching on paper trading: GitHub and Telegram |
| `data/` | Local price cache, not in git |
