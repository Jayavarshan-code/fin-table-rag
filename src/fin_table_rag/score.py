"""Score an answer against the exact gold values (no model involved)."""

from __future__ import annotations

import math

REL_TOL = 5e-4          # 0.05%: rounding in how the model writes a number
RATIO_TOL = 1e-3        # a margin within 0.1 percentage point
PCT_TOL = 0.1           # a percent change within 0.1 point
UNIT_FACTORS = (1e3, 1e6, 1e9)


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def value_ok(got, gold: float, scale: int | None) -> bool:
    """Equal to the gold value, allowing the rounding the filing itself prints (half a unit of its scale)."""
    got = _num(got)
    if got is None:
        return False
    half_unit = 0.5 * 10 ** (scale or 0)
    return abs(got - gold) <= max(half_unit, REL_TOL * abs(gold))


def unit_error(got, gold: float) -> bool:
    """Right digits, wrong magnitude: the "in millions" trap."""
    got = _num(got)
    if got is None or got == 0 or gold == 0:
        return False
    ratio = abs(gold / got)
    return any(abs(ratio / f - 1) < 0.01 or abs(ratio * f - 1) < 0.01 for f in UNIT_FACTORS)


def score(question: dict, reply: dict | None) -> dict:
    """{'correct': bool, 'refused': bool, 'unit_error': bool, ...parts} for one question and the parsed reply."""
    gold, kind, scale = question["gold"], question["kind"], question.get("scale")
    if reply is None:
        return {"correct": False, "refused": False, "unit_error": False, "unusable": True}
    refused = reply.get("answerable") is False or (reply.get("answerable") is not True and reply.get("value_usd") is None
                                                  and reply.get("ratio") is None)
    out = {"refused": bool(refused), "unit_error": False, "unusable": False}
    if kind == "unanswerable":
        out["correct"] = bool(refused)
        return out
    if refused:
        out["correct"] = False
        return out
    if kind == "lookup":
        out["correct"] = value_ok(reply.get("value_usd"), gold["value"], scale)
        out["unit_error"] = not out["correct"] and unit_error(reply.get("value_usd"), gold["value"])
    elif kind == "change":
        a = value_ok(reply.get("value_usd"), gold["value"], scale)
        b = value_ok(reply.get("previous_value_usd"), gold["previous_value"], scale)
        pct, gp = _num(reply.get("percent_change")), gold.get("percent_change")
        c = pct is not None and gp is not None and abs(pct - gp) <= PCT_TOL
        out.update(value_ok=a, previous_ok=b, percent_ok=c, correct=a and b and c)
        out["unit_error"] = not (a and b) and (unit_error(reply.get("value_usd"), gold["value"])
                                               or unit_error(reply.get("previous_value_usd"), gold["previous_value"]))
    elif kind == "ratio":
        r = _num(reply.get("ratio"))
        out["correct"] = r is not None and abs(r - gold["value"]) <= RATIO_TOL
    else:
        out["correct"] = False
    return out


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)
