"""Turn the evidence into REJECT, NEEDS WORK or PAPER-TRADE.

The rules and pass marks are fixed in advance (config/validation.yaml).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

REJECT, NEEDS_WORK, PAPER_TRADE = "REJECT", "NEEDS WORK", "PAPER-TRADE"


@dataclass(frozen=True)
class Check:
    """One question with a yes/no answer.

    Failing a `fatal` check means REJECT, a `required` one NEEDS WORK. A `warning` is only noted.
    """

    question: str
    passed: bool
    detail: str
    level: str  # fatal | required | warning


def judge(evidence: dict[str, Any], limits: dict[str, float]) -> dict[str, Any]:
    """Apply every rule. `evidence` is the result of the validation suite."""
    free = evidence["metrics"]["without_stop"]
    stopped = evidence["metrics"]["with_stop"]
    btc, same_coins = evidence["metrics"]["btc_hold"], evidence["metrics"]["equal_weight"]
    entry_p = evidence["entry"]["all"]["p_value"] if evidence["entry"]["all"] else 1.0
    pattern_p = evidence["permutation"]["p_value"]
    holdout = evidence["holdout"]
    sharpe = free["sharpe"] or 0.0
    p_limit, hopeless = limits["max_p_value"], limits["reject_p_value"]

    def num(value: float | None) -> str:
        return f"{value or 0:.2f}"

    checks = [
        Check(
            "Does it make money after costs?", free["total_return"] > 0,
            f"{free['total_return']:+.0%} over the test period", "fatal",
        ),
        Check(
            "Is there any evidence of skill?", min(entry_p, pattern_p) <= hopeless,
            f"chance of luck alone: {entry_p:.1%} (entry timing), {pattern_p:.1%} "
            "(scrambled prices)", "fatal",
        ),
        Check(
            "Are its entries better timed than random ones in the same coins?",
            entry_p <= p_limit,
            f"random timing does as well {entry_p:.1%} of the time (limit {p_limit:.0%})",
            "required",
        ),
        Check(
            "Does it need real price patterns to work?", pattern_p <= p_limit,
            f"scrambled prices do as well {pattern_p:.1%} of the time (limit {p_limit:.0%})",
            "required",
        ),
        Check(
            "Is it better than holding BTC, for the risk taken?", sharpe > (btc["sharpe"] or 0),
            f"Sharpe {num(sharpe)} against {num(btc['sharpe'])}", "required",
        ),
        _against_same_coins(free, same_coins, limits["max_drawdown_vs_benchmark"]),
        _outside_bull_markets(evidence),
        Check(
            "Do nearby settings work too?",
            sharpe > 0 and evidence["jitter"]["median"] >= limits["min_jitter_ratio"] * sharpe,
            f"typical Sharpe with nearby settings is {num(evidence['jitter']['median'])}, "
            f"against {num(sharpe)}", "required",
        ),
        Check(
            "Is the edge still convincing after counting every variant tried?",
            evidence["deflated"]["probability"] >= limits["min_deflated_sharpe"],
            f"{evidence['deflated']['probability']:.0%} confidence after "
            f"{evidence['deflated']['trials']} tried settings "
            f"(needs {limits['min_deflated_sharpe']:.0%})", "required",
        ),
        Check(
            "Does it survive its own drawdown stop?", evidence["halted"] is None,
            "never tripped" if evidence["halted"] is None else
            f"tripped ({evidence['halted']}), which ends with {stopped['total_return']:+.0%}",
            "required",
        ),
        Check(
            "Would it have worked in other versions of history?",
            evidence["synthetic"]["percentile"] <= limits["max_synthetic_percentile"],
            f"the real history was kinder than {evidence['synthetic']['percentile']:.0f}% of "
            "simulated ones", "warning",
        ),
    ]
    if holdout:
        checks += _holdout_checks(holdout, sharpe, limits["min_holdout_sharpe_ratio"])
    else:
        checks.append(
            Check("Does it work on data it has never seen?", False, "not tested yet", "required")
        )

    if early := evidence.get("early"):
        unseen = early["metrics"]["sharpe"] or 0.0
        needed = limits["min_holdout_sharpe_ratio"] * sharpe
        checks.append(Check(
            "Did it also work in an earlier period it has never seen?",
            early["metrics"]["total_return"] > 0 and unseen >= needed,
            f"{early['metrics']['total_return']:+.0%} in {early['period'][0][:4]}-"
            f"{early['period'][1][:4]}, against {early['equal_weight']['total_return']:+.0%} for "
            f"holding the same coins; Sharpe {unseen:.2f}, needs {needed:.2f}", "required",
        ))
    else:
        checks.append(Check("Did it also work in an earlier period it has never seen?", False,
                            "not tested yet", "required"))

    failed = {level: [c for c in checks if not c.passed and c.level == level]
              for level in ("fatal", "required")}
    verdict = REJECT if failed["fatal"] else NEEDS_WORK if failed["required"] else PAPER_TRADE
    return {"verdict": verdict, "checks": [asdict(check) for check in checks]}


def _against_same_coins(free: dict, held: dict, ratio: float) -> Check:
    better = (free["sharpe"] or 0) > (held["sharpe"] or 0)
    calmer = free["max_drawdown"] >= ratio * held["max_drawdown"]
    detail = (
        f"Sharpe {free['sharpe'] or 0:.2f} against {held['sharpe'] or 0:.2f}; worst drop "
        f"{free['max_drawdown']:.0%} against {held['max_drawdown']:.0%}"
    )
    question = "Is it better than simply holding the same coins?"
    return Check(question, better or (calmer and free["total_return"] > 0), detail, "required")


def _outside_bull_markets(evidence: dict[str, Any]) -> Check:
    growth = 1.0
    for part in (evidence["regimes"], (evidence["holdout"] or {}).get("regimes", {})):
        for name, stats in part.items():
            if name != "bull":
                growth *= 1 + stats["return"]
    return Check(
        "Does it make money outside bull markets?", growth > 1,
        f"{growth - 1:+.0%} across all choppy and bear periods", "required",
    )


def _holdout_checks(holdout: dict[str, Any], sharpe: float, ratio: float) -> list[Check]:
    result, held = holdout["metrics"], holdout["equal_weight"]
    unseen = result["sharpe"] or 0.0
    return [
        Check(
            "Does it make money on data it has never seen?", result["total_return"] > 0,
            f"{result['total_return']:+.0%}, against {held['total_return']:+.0%} for holding "
            "the same coins", "fatal",
        ),
        Check(
            "Is it as good on unseen data as before?", unseen >= ratio * sharpe,
            f"Sharpe {unseen:.2f} on unseen data, against {sharpe:.2f}", "required",
        ),
    ]
