"""Turn saved validation evidence into a self-contained HTML report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from markupsafe import Markup

from bot.reporting import page
from bot.reporting.page import LABELS, money, number, percent, term

REGIME_LABELS = {"bull": "Bull", "choppy": "Choppy", "bear": "Bear"}
PARTS = {"fatal": "bad", "required": "bad", "warning": "warn"}


def build_report(evidence_file: Path) -> Path:
    """Write the report next to its evidence file."""
    evidence = json.loads(evidence_file.read_text())
    output = evidence_file.with_suffix(".html")
    output.write_text(page.render("validation.html", **_context(evidence)))
    return output


def _context(e: dict[str, Any]) -> dict[str, Any]:
    name = e["strategy"]
    return {
        "e": e,
        "label": LABELS[name],
        "headline": _headline(e),
        "checks": [c | {"kind": "good" if c["passed"] else PARTS[c["level"]]} for c in e["checks"]],
        "free": e["metrics"]["without_stop"],
        "growth": _growth(name, e["curves"]),
        "drawdown": _drawdown(name, e["curves"]),
        "metrics": _metrics_table(name, e["metrics"]),
        "years": _years(name, e["metrics"]),
        "regimes": _regimes(e["regimes"]),
        "worst": _worst(e["worst_drawdowns"]),
        "coins": _coins(name, e["profit"]),
        "entry_chart": _entry_chart(name, e["entry"]["all"]),
        "entry_table": _entry_table(e["entry"]),
        "permutation": page.histogram(
            e["permutation"]["histogram"], e["permutation"]["actual"], name, False, "Sharpe"),
        "synthetic": page.histogram(
            e["synthetic"]["histogram"], e["synthetic"]["actual"], name, False, "Sharpe"),
        "order": _trade_order(name, e["trade_order"]),
        "fan": _fan(name, e["expected_range"]),
        "fan_table": _fan_table(e["expected_range"]),
        "heatmap": _heatmap(e["jitter"]["heatmap"], e["frozen"]["params"]),
        "single": _single(e["jitter"]["single"], e["jitter"]["heatmap"]),
        "params": page.table(["Setting", "Value"], [[k, v] for k, v in e["frozen"]["params"].items()]),
        "holdout": _holdout(name, e["holdout"]) if e["holdout"] else None,
        "early": _holdout(name, e["early"]) if e.get("early") else None,
    }


def _headline(e: dict[str, Any]) -> dict[str, str]:
    """The verdict in one plain paragraph."""
    failed = [c for c in e["checks"] if not c["passed"] and c["level"] != "warning"]
    free, held = e["metrics"]["without_stop"], e["metrics"]["equal_weight"]
    facts = (
        f"From {e['period'][0]} to {e['period'][1]} it returned {percent(free['total_return'])} "
        f"after costs, with a worst drop of {percent(free['max_drawdown'])}. Simply holding the "
        f"same coins returned {percent(held['total_return'])}, with a worst drop of "
        f"{percent(held['max_drawdown'])}."
    )
    passed = sum(c["passed"] for c in e["checks"])
    kind, opening = {
        "REJECT": ("bad", "This strategy should not be traded."),
        "NEEDS WORK": ("warn", "This strategy isn't ready for paper trading."),
        "PAPER-TRADE": ("good", "This strategy has earned a paper-trading test. That is not proof "
                                "that it will make money."),
    }[e["verdict"]]
    if failed == [c for c in failed if c["detail"] == "not tested yet"] and failed:
        opening = "Everything passes so far, but it hasn't been tested on unseen data yet."
    return {"kind": kind, "opening": opening, "facts": facts,
            "score": f"{passed} of {len(e['checks'])} checks passed"}


def _runs(name: str, curves: dict[str, dict]) -> dict[str, dict]:
    """Chart lines: benchmarks first so that the strategy is drawn on top."""
    return {
        "equal_weight": {"name": "equal_weight", "values": curves["equal_weight"]},
        "btc_hold": {"name": "btc_hold", "values": curves["btc_hold"]},
        "with_stop": {"name": name, "values": curves["with_stop"], "label": "With 30% stop",
                      "extra": {"line": {"width": 1.5, "dash": "dot"}}},
        "without_stop": {"name": name, "values": curves["without_stop"]},
    }


def _growth(name: str, curves: dict[str, Any]) -> Markup:
    return page.growth_chart(curves["dates"], _runs(name, curves["nav"]))


def _drawdown(name: str, curves: dict[str, Any]) -> Markup:
    traces = [
        page.line(item["name"], curves["dates"], item["values"], item.get("label"),
                  hovertemplate="%{y:.0%}", **item.get("extra", {}))
        for key, item in _runs(name, curves["drawdown"]).items() if key != "with_stop"
    ]
    traces[-1] |= {"fill": "tozeroy", "fillcolor": f"${name}@0.1"}
    return page.chart(traces, {"yaxis": {"tickformat": ".0%"}}, 280)


def _metrics_table(name: str, metrics: dict[str, dict]) -> Markup:
    rows = [
        ("Total return", "total_return", percent), ("Growth per year", "cagr", percent),
        ("Max drawdown", "max_drawdown", percent), ("Sharpe", "sharpe", number),
        ("Sortino", "sortino", number), ("Calmar", "calmar", number),
        ("Win rate", "win_rate", percent), ("Profit factor", "profit_factor", number),
        ("Average win", "average_win_usd", money), ("Average loss", "average_loss_usd", money),
        ("Trades", "trades", lambda v: number(v, 0)),
        ("Trades per week", "trades_per_week", lambda v: number(v, 1)),
        ("Time invested", "exposure", percent), ("Fees", "fees_usd", money),
        ("Slippage", "slippage_usd", money),
        ("Costs vs gross profit", "costs_pct_of_gross_profit", percent),
    ]
    columns = ["without_stop", "with_stop", "btc_hold", "equal_weight"]
    held = {"trades", "trades_per_week"}  # buy-and-hold never closes a trade

    def cell(column: str, key: str, show: Any) -> str:
        if column in LABELS and key in held:
            return "–"
        return show(metrics[column][key])

    return page.table(
        ["", LABELS[name], "With 30% stop", LABELS["btc_hold"], LABELS["equal_weight"]],
        [[term(title), *(cell(c, key, show) for c in columns)] for title, key, show in rows],
    )


def _years(name: str, metrics: dict[str, dict]) -> Markup:
    columns = ["without_stop", "btc_hold", "equal_weight"]
    years = metrics["without_stop"]["return_by_year"]
    return page.table(
        ["Year", LABELS[name], LABELS["btc_hold"], LABELS["equal_weight"]],
        [[y, *(percent(metrics[c]["return_by_year"].get(y), sign=True) for c in columns)]
         for y in years],
    )


def _regimes(regimes: dict[str, dict]) -> Markup:
    return page.table(
        ["Market", "Days", "Return", term("Sharpe")],
        [[REGIME_LABELS[k], v["days"], percent(v["return"], sign=True), number(v["sharpe"])]
         for k, v in regimes.items()],
    )


def _worst(drawdowns: list[dict]) -> Markup:
    return page.table(
        ["Peak", "Lowest", "Recovered", "Drop"],
        [[d["peak"], d["low"], d["recovered"] or "not yet", percent(d["depth"])] for d in drawdowns],
    )


def _coins(name: str, profit: dict[str, Any]) -> Markup:
    coins = sorted(profit["by_coin"].items(), key=lambda item: item[1])
    trace = {
        "type": "bar", "orientation": "h", "y": [c for c, _ in coins], "x": [v for _, v in coins],
        "marker": {"color": f"${name}"}, "text": [money(v) for _, v in coins],
        "textposition": "outside", "cliponaxis": False, "hoverinfo": "skip", "width": 0.55,
    }
    values = [v for _, v in coins]
    low, high = min(*values, 0), max(*values, 0)
    room = (high - low) * 0.22 or 1
    layout = {"xaxis": {"showticklabels": False, "range": [low - (1.6 * room if low < 0 else 0), high + 1.3 * room]},
              "yaxis": {"showgrid": False}}
    return page.chart([trace], layout, 40 * len(coins) + 40)


def _entry_chart(name: str, entry: dict | None) -> Markup:
    if not entry:
        return Markup("<p>Too few trades to test.</p>")
    return page.histogram(entry["random"], entry["actual"], name, True, "Average result per trade, before costs")


def _entry_table(entries: dict[str, dict | None]) -> Markup:
    names = {"all": "Whole period", **REGIME_LABELS}
    return page.table(
        ["Market", "Trades", "Average trade", "Chance it's luck"],
        [[names[k], v["trades"], percent(v["actual"], 2, True), percent(v["p_value"], 1)] if v
         else [names[k], "too few", "–", "–"] for k, v in entries.items()],
    )


def _trade_order(name: str, order: dict | None) -> dict[str, Any] | None:
    if not order:
        return None
    rows = [
        [title, *(percent(order[key]["percentiles"][p]) for p in ("p5", "p50", "p95")),
         percent(order["actual"][key])]
        for title, key in (("Final result", "final"), ("Max drawdown", "drawdown"))
    ]
    drops = order["drawdown"]
    return {
        "chart": page.histogram(drops["histogram"], order["actual"]["drawdown"], name, True, "Worst drop"),
        "table": page.table(["", "5th percentile", "Middle", "95th percentile", "Real result"], rows),
    }


def fan_traces(name: str, bands: dict[str, list[float]]) -> list[dict]:
    """Shaded range of expected returns by day, plus its middle line."""
    days = list(range(1, len(bands["return_p50"]) + 1))

    def edge(key: str, **extra: Any) -> dict[str, Any]:
        base = {"line": {"width": 0}, "hoverinfo": "skip", "showlegend": False}
        return page.line(name, days, bands[key], **(base | extra))

    shade = {"fill": "tonexty", "fillcolor": f"${name}@0.18", "showlegend": True}
    traces = [
        edge("return_p5"),
        edge("return_p95", **shade, name="9 in 10 outcomes"),
        edge("return_p25"),
        edge("return_p75", **shade, name="Middle half"),
        page.line(name, days, bands["return_p50"], "Middle outcome", hovertemplate="%{y:.0%}"),
    ]
    return traces


def _fan(name: str, bands: dict[str, list[float]]) -> Markup:
    layout = {"xaxis": {"title": {"text": "Days of trading"}}, "yaxis": {"tickformat": ".0%"}}
    return page.chart(fan_traces(name, bands), layout, 340)


def _fan_table(bands: dict[str, list[float]]) -> Markup:
    days = [d for d in (30, 90, 180, 365) if d <= len(bands["return_p50"])]
    keys = ["return_p5", "return_p50", "return_p95", "drawdown_p95"]
    return page.table(
        ["After", "Bad case", "Middle", "Good case", "Severe drop"],
        [[f"{d} days", *(percent(bands[k][d - 1]) for k in keys)] for d in days],
    )


def _heatmap(heat: dict[str, Any], params: dict[str, Any]) -> Markup:
    values = [v for row in heat["sharpe"] for v in row]
    limit = max(abs(v) for v in values) or 1
    x, y = ([f"{v:g}" for v in heat[axis]] for axis in ("x", "y"))
    trace = {
        "type": "heatmap", "x": x, "y": y, "z": heat["sharpe"], "zmin": -limit, "zmax": limit,
        "colorscale": [[0, "$negative"], [0.5, "$neutral"], [1, "$positive"]], "xgap": 2, "ygap": 2,
        "text": [[f"{v:.2f}" for v in row] for row in heat["sharpe"]], "texttemplate": "%{text}",
        "hovertemplate": f"{heat['x_name']} %{{x}}<br>{heat['y_name']} %{{y}}<br>Sharpe %{{z:.2f}}"
                         "<extra></extra>",
        "showscale": False,
    }
    column = x.index(f"{params[heat['x_name']]:g}")
    row = y.index(f"{params[heat['y_name']]:g}")
    layout = {
        "hovermode": "closest",
        "xaxis": {"type": "category", "title": {"text": heat["x_name"]}},
        "yaxis": {"type": "category", "title": {"text": heat["y_name"]}, "showgrid": False},
        "shapes": [{"type": "rect", "x0": column - 0.5, "x1": column + 0.5, "y0": row - 0.5,
                    "y1": row + 0.5, "line": {"color": "$ink", "width": 2}}],
    }
    return page.chart([trace], layout, 320)


def _single(results: list[dict], heat: dict[str, Any]) -> Markup:
    changes = sorted({r["change"] for r in results})
    names = list(dict.fromkeys(r["param"] for r in results))
    found = {(r["param"], r["change"]): r for r in results}

    def cell(param: str, change: float) -> str:
        result = found.get((param, change))
        return f"{number(result['sharpe'])}" if result else "same"

    return page.table(
        ["Setting moved by", *(percent(c, sign=True) for c in changes)],
        [[n, *(cell(n, c) for c in changes)] for n in names],
    )


def _holdout(name: str, holdout: dict[str, Any]) -> dict[str, Any]:
    metrics = {
        "without_stop": holdout["metrics"], "with_stop": holdout["with_stop"],
        "btc_hold": holdout["btc_hold"], "equal_weight": holdout["equal_weight"],
    }
    return {
        "period": holdout["period"],
        "evaluated": holdout["evaluated"],
        "growth": _growth(name, holdout["curves"]),
        "metrics": _metrics_table(name, metrics),
        "years": _years(name, metrics),
        "regimes": _regimes(holdout["regimes"]),
    }
