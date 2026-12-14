"""Shared look and building blocks for the dashboard and validation reports.

Charts are Plotly figures whose colours are names like `$trend_4h` or `$ink`. The page swaps in
real values for light or dark mode when drawing, so one figure serves both. `$ink@0.1` is the same
colour at 10% opacity.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader
from markupsafe import Markup

TEMPLATES = Path(__file__).parent / "templates"

# One fixed colour per strategy everywhere; baselines are greys. (light, dark)
COLORS = {
    "trend_4h": ("#257de0", "#338ced"),
    "meanrev_1h": ("#f47230", "#e76624"),
    "rotation_1d": ("#00b894", "#00a888"),
    "ensemble_1d": ("#6a4ce2", "#9887ef"),
    "tsmom_1d": ("#f2a600", "#d28e05"),
    "slowtrend_1d": ("#008a17", "#0aac23"),
    "pullback_1d": ("#ee7fac", "#e24d8b"),
    "squeeze_1d": ("#0095b0", "#2aa5bf"),
    "volmom_1d": ("#a8572b", "#c9794a"),
    "btc_hold": ("#666666", "#b5b5b5"),
    "equal_weight": ("#a6a6a6", "#777777"),
    "eth_hold": ("#858585", "#969696"),
    "cash": ("#c2c2c2", "#5c5c5c"),
    "sp500": ("#333333", "#e0e0e0"),
    "ink": ("#191919", "#efefef"),
    "muted": ("#666666", "#9c9c9c"),
    "grid": ("#e7e7e7", "#303030"),
    "axis": ("#c2c2c2", "#474747"),
    "surface": ("#ffffff", "#191919"),
    "good": ("#0aac23", "#0aac23"),
    "bad": ("#dc3c3d", "#dc3c3d"),
    "warn": ("#fbb315", "#fbb315"),
    "neutral": ("#efefef", "#383838"),
    "positive": ("#257de0", "#338ced"),
    "negative": ("#ec4647", "#eb6263"),
}
LABELS = {
    "trend_4h": "Trend (4h)",
    "meanrev_1h": "Mean reversion (1h)",
    "rotation_1d": "Rotation (daily)",
    "ensemble_1d": "Trend ensemble (daily)",
    "tsmom_1d": "Monthly momentum (daily)",
    "slowtrend_1d": "Slow trend (daily)",
    "pullback_1d": "Pullback (daily)",
    "squeeze_1d": "Quiet breakout (daily)",
    "volmom_1d": "Volume momentum (daily)",
    "btc_hold": "Hold BTC",
    "eth_hold": "Hold ETH",
    "equal_weight": "Hold all coins equally",
    "sp500": "S&P 500 (shares)",
    "cash": "Cash",
}
# For phone messages and narrow spaces, at most eight characters.
SHORT = {
    "trend_4h": "Trend 4h", "meanrev_1h": "Mean rev", "rotation_1d": "Rotation",
    "ensemble_1d": "Ensemble", "tsmom_1d": "Momentum", "slowtrend_1d": "Slow",
    "pullback_1d": "Pullback", "squeeze_1d": "Breakout", "volmom_1d": "Vol. mom", "btc_hold": "Hold BTC", "eth_hold": "Hold ETH",
    "equal_weight": "Hold all", "cash": "Cash", "sp500": "S&P 500",
}
# Plain-language explanations, shown wherever the metric appears.
GLOSSARY = {
    "Total return": "How much the account grew or shrank over the whole period.",
    "Growth per year": "The steady yearly growth that would give the same total return.",
    "Max drawdown": "The biggest drop from a peak: the worst pain you'd have felt.",
    "Sharpe": "Return earned for the ups and downs suffered. Above 1 is good; holding BTC is "
    "often around 0.5 to 1.",
    "Sortino": "Like Sharpe, but only counts the downs as risk.",
    "Calmar": "Growth per year divided by the max drawdown.",
    "Win rate": "Share of trades that made money. Low is fine if winners are much bigger than "
    "losers.",
    "Profit factor": "Money won divided by money lost. Below 1 loses money.",
    "Average win": "Average profit of the trades that made money.",
    "Average loss": "Average loss of the trades that lost money.",
    "Trades": "Finished trades: a buy and the sale that closed it.",
    "Trades per week": "How often it trades. More trades mean more fees.",
    "Time invested": "Average share of the account in coins rather than cash.",
    "Fees": "Paid to the exchange.",
    "Slippage": "Lost by buying slightly above and selling slightly below the quoted price.",
    "Costs vs gross profit": "Share of the winning trades' profit that went on fees and slippage.",
}


def percent(value: float | None, digits: int = 0, sign: bool = False) -> str:
    if value is None:
        return "–"
    return f"{100 * value:{'+' if sign else ''},.{digits}f}%".replace("-", "−")


def money(value: float | None) -> str:
    if value is None:
        return "–"
    digits = 2 if abs(value) < 1000 else 0
    return f"{'−' if value < 0 else ''}${abs(value):,.{digits}f}"


def price(value: float) -> str:
    """Prices from fractions of a cent (DOGE) to tens of thousands (BTC)."""
    return f"${value:,.2f}" if value >= 10 else f"${value:.4f}"


def signed(value: float | None) -> str:
    """Money won or lost."""
    if value is None:
        return "–"
    value = round(value, 2)
    return f"+{money(value)}" if value > 0 else money(value or 0.0)


def number(value: float | None, digits: int = 2) -> str:
    return "–" if value is None else f"{value:,.{digits}f}".replace("-", "−")


def term(name: str) -> Markup:
    """A metric name with its explanation on hover, tap or keyboard focus."""
    text = html.escape(GLOSSARY[name])
    return Markup(
        f'<span class="term" tabindex="0">{html.escape(name)}<span class="tip" role="tooltip">'
        f"{text}</span></span>"
    )


def chart(traces: list[dict], layout: dict | None = None, height: int = 320) -> Markup:
    """Embed a figure. Drawn by `templates/page.js`, which also supplies the common style."""
    figure = json.dumps({"data": traces, "layout": layout or {}}, allow_nan=False)
    figure = figure.replace("</", "<\\/")  # can't end the script element early
    return Markup(
        f'<div class="chart" style="height:{height}px">'
        f'<script type="application/json">{figure}</script></div>'
    )


def table(header: list[Any], rows: list[list[Any]]) -> Markup:
    """First column is text, the rest are right-aligned figures. Scrolls sideways on phones."""
    head = "".join(f"<th>{_cell(h)}</th>" for h in header)
    body = "".join(f"<tr>{''.join(f'<td>{_cell(c)}</td>' for c in row)}</tr>" for row in rows)
    return Markup(
        f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    )


def _cell(value: Any) -> str:
    return str(value) if isinstance(value, Markup) else html.escape(str(value))


def line(key: str, x: list, y: list, label: str | None = None, **extra: Any) -> dict[str, Any]:
    """A line in the fixed colour of a strategy or baseline."""
    trace = {
        "type": "scatter", "mode": "lines", "name": label or LABELS[key], "x": x, "y": y,
        "line": {"color": f"${key}", "width": 2},
    }
    return _merge(trace, extra)


def histogram(
    data: dict[str, list[float]], actual: float, color: str, as_percent: bool, name: str
) -> Markup:
    """Distribution of simulated results, with the real one marked by a dashed line."""
    edges, counts = data["edges"], data["counts"]
    centers = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
    show = (lambda v: percent(v, 1)) if as_percent else number
    bars = {
        "type": "bar", "x": centers, "y": counts, "marker": {"color": f"${color}"},
        "hovertext": [f"{show(a)} to {show(b)}: {c} simulations" for a, b, c
                      in zip(edges, edges[1:], counts)],
        "hoverinfo": "text", "opacity": 0.55, "name": "Simulated",
    }
    low, high = min(edges[0], actual), max(edges[-1], actual)
    margin = (high - low) * 0.05
    right = actual > (low + high) / 2
    layout = {
        "bargap": 0.12,
        "showlegend": False,
        "xaxis": {"range": [low - margin, high + margin], "title": {"text": name},
                  "tickformat": ".0%" if as_percent and high - low > 0.05
                  else ".1%" if as_percent else ""},
        "yaxis": {"title": {"text": "Simulations"}},
        "shapes": [{"type": "line", "x0": actual, "x1": actual, "yref": "paper", "y0": 0, "y1": 1,
                    "line": {"color": "$ink", "width": 2, "dash": "6px,4px"}}],
        "annotations": [{"x": actual, "yref": "paper", "y": 1, "yanchor": "bottom",
                         "xanchor": "right" if right else "left", "showarrow": False,
                         "text": f"Real result: {show(actual)}"}],
    }
    return chart([bars], layout, 260)


def growth_chart(dates: list[str], navs: dict[str, dict], log: bool = True) -> Markup:
    """Value of $1 over time. `navs` maps a trace id to {name, label, values, extra}."""
    traces = [
        line(item["name"], dates, item["values"], item.get("label"),
             hovertemplate="$%{y:.2f}", **item.get("extra", {}))
        for item in navs.values()
    ]
    layout: dict[str, Any] = {"yaxis": {"tickprefix": "$", "title": {"text": "Value of $1"}}}
    if log:
        values = [v for item in navs.values() for v in item["values"] if v > 0]
        low, high = math.log10(min(values)), math.log10(max(values))
        ticks = [t * 10**e for e in range(-3, 6) for t in (1, 2, 5)]
        ticks = [t for t in ticks if low - 0.1 <= math.log10(t) <= high + 0.1]
        layout["yaxis"] |= {"type": "log", "tickvals": ticks, "ticktext": [f"{t:g}" for t in ticks],
                            "range": [low - 0.05, high + 0.05]}
    return chart(traces, layout, 360)


def render(template: str, **context: Any) -> str:
    """Build a self-contained page: styles, scripts and data are all inside it."""
    from plotly.offline import get_plotlyjs

    environment = Environment(
        loader=FileSystemLoader(TEMPLATES), autoescape=True, trim_blocks=True, lstrip_blocks=True
    )
    environment.filters |= {"percent": percent, "money": money, "number": number}
    environment.globals |= {
        "term": term,
        "css": Markup((TEMPLATES / "page.css").read_text()),
        "js": Markup((TEMPLATES / "page.js").read_text()),
        "plotly_js": Markup(get_plotlyjs()),
        "colors": Markup(json.dumps(COLORS)),
        "color_css": {
            mode: Markup("".join(f"--{k}:{v[i]};" for k, v in COLORS.items()))
            for i, mode in enumerate(("light", "dark"))
        },
    }
    return environment.get_template(template).render(**context)


def _merge(base: dict, extra: dict) -> dict:
    for key, value in extra.items():
        base[key] = {**base[key], **value} if isinstance(value, dict) and key in base else value
    return base
