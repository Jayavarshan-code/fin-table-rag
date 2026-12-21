"""Build an answer key from the tags themselves: the numbers are exact, so nobody has to label them.

Question kinds
  lookup        "What was Apple's net sales for the fiscal year ended September 27, 2025?"   gold: the value
  change        "How did X's net income change from fiscal 2024 to fiscal 2025?"             gold: both values, change, percent
  ratio         "What was X's net profit margin ..."                                         gold: computed by code
  unanswerable  a period after the latest filing, or a figure the company never reports      gold: refuse

Each question records the scale the filing printed it in (units, thousands, millions), so results can be
sliced by the "in millions" trap. Only entity-wide facts (no breakdown) are used, and a metric is taken from
the first concept in its priority list that the company actually reports."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from dataclasses import dataclass, asdict

# metric key -> (words used in the question, kind of period, concepts in priority order)
METRICS = {
    "revenue": ("net revenue", "duration", ["us-gaap:Revenues", "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
                                            "us-gaap:SalesRevenueNet", "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax"]),
    "net_income": ("net income", "duration", ["us-gaap:NetIncomeLoss", "us-gaap:ProfitLoss"]),
    "operating_income": ("operating income", "duration", ["us-gaap:OperatingIncomeLoss"]),
    "gross_profit": ("gross profit", "duration", ["us-gaap:GrossProfit"]),
    "operating_cash_flow": ("net cash provided by operating activities", "duration",
                            ["us-gaap:NetCashProvidedByUsedInOperatingActivities"]),
    "total_assets": ("total assets", "instant", ["us-gaap:Assets"]),
    "total_liabilities": ("total liabilities", "instant", ["us-gaap:Liabilities"]),
    "equity": ("total stockholders' equity", "instant", ["us-gaap:StockholdersEquity",
                                                         "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]),
    "cash": ("cash and cash equivalents", "instant", ["us-gaap:CashAndCashEquivalentsAtCarryingValue"]),
}
RATIOS = {"net_margin": ("net profit margin (net income divided by revenue)", "net_income", "revenue")}
NEVER_REPORTED = {"gross_profit": "gross profit"}  # asked of a company that never tags it: the right answer is to refuse


@dataclass
class Question:
    id: str
    kind: str
    ticker: str
    company: str
    question: str
    gold: dict
    scale: int | None = None


def _date(iso: str) -> str:
    d = dt.date.fromisoformat(iso)
    return f"{d.strftime('%B')} {d.day}, {d.year}"


def _is_year(start: str, end: str) -> bool:
    return 350 <= (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days <= 380


def _entity_wide(conn: sqlite3.Connection, ticker: str, concept: str, kind: str) -> dict[str, tuple[float, int, str | None]]:
    """period end -> (value, scale, period start) for the company-wide figure; annual durations only."""
    rows = conn.execute(
        "SELECT u.period_end, u.value, u.scale, u.period_start, u.accession FROM unique_facts u JOIN filings f USING(accession)"
        " WHERE f.ticker = ? AND u.concept = ? AND u.has_dimensions = 0 AND u.period_kind = ? AND u.unit = 'iso4217:USD'",
        (ticker, concept, kind)).fetchall()
    out: dict[str, tuple[float, int, str | None]] = {}
    newest: dict[str, tuple] = {}
    for end, value, scale, start, accession in rows:
        if kind == "duration" and not _is_year(start, end):
            continue
        # a company may restate an earlier year in its newer filing: the newest filing's figure is the answer
        parts = accession.split("-")
        key = (parts[1], parts[2]) if len(parts) == 3 else (accession,)
        if end not in newest or key > newest[end]:
            newest[end] = key
            out[end] = (value, scale, start)
    return out


def _series(conn, ticker: str, metric: str) -> dict[str, tuple[float, int, str | None]]:
    _, kind, concepts = METRICS[metric]
    for concept in concepts:
        found = _entity_wide(conn, ticker, concept, kind)
        if found:
            return found
    return {}


def _phrase(metric: str, end: str, start: str | None) -> str:
    words, kind, _ = METRICS[metric]
    return f"{words} for the fiscal year ended {_date(end)}" if kind == "duration" else f"{words} as of {_date(end)}"


def generate(conn: sqlite3.Connection) -> list[Question]:
    questions: list[Question] = []
    companies = conn.execute("SELECT DISTINCT ticker, company FROM filings ORDER BY ticker").fetchall()
    for ticker, company in companies:
        name = company.title() if company and company.isupper() else company
        series = {m: _series(conn, ticker, m) for m in METRICS}
        latest_end = max((max(s) for s in series.values() if s), default=None)
        for metric, found in series.items():
            if not found:
                continue
            ends = sorted(found, reverse=True)
            end = ends[0]
            value, scale, start = found[end]
            questions.append(Question(f"{ticker}-{metric}-{end}-lookup", "lookup", ticker, name,
                                      f"What was {name}'s {_phrase(metric, end, start)}?",
                                      {"value": value, "unit": "USD", "period_end": end}, scale))
            if len(ends) >= 2:
                prev = ends[1]
                pv, _, _ = found[prev]
                change = value - pv
                pct = None if pv == 0 else 100.0 * change / abs(pv)
                words, kind, _c = METRICS[metric]
                label = "as of" if kind == "instant" else "for fiscal years ended"
                questions.append(Question(
                    f"{ticker}-{metric}-{end}-change", "change", ticker, name,
                    f"How did {name}'s {words} change between {_date(prev)} and {_date(end)}?",
                    {"value": value, "previous_value": pv, "change": change, "percent_change": pct, "unit": "USD",
                     "period_end": end, "previous_period_end": prev}, scale))
        for key, (words, num, den) in RATIOS.items():
            a, b = series.get(num), series.get(den)
            if a and b:
                shared = sorted(set(a) & set(b), reverse=True)
                if shared and b[shared[0]][0]:
                    end = shared[0]
                    questions.append(Question(
                        f"{ticker}-{key}-{end}-ratio", "ratio", ticker, name,
                        f"What was {name}'s {words} for the fiscal year ended {_date(end)}?",
                        {"value": a[end][0] / b[end][0], "period_end": end, "numerator": a[end][0], "denominator": b[end][0],
                         "as_percent": 100.0 * a[end][0] / b[end][0]}, max(a[end][1], b[end][1])))
        if latest_end:
            future = f"{int(latest_end[:4]) + 2}"
            questions.append(Question(
                f"{ticker}-future-unanswerable", "unanswerable", ticker, name,
                f"What was {name}'s net income for the fiscal year ended December 31, {future}?",
                {"refuse": True, "reason": "a period after the latest filing"}))
        for metric, words in NEVER_REPORTED.items():
            if not series.get(metric):
                questions.append(Question(
                    f"{ticker}-{metric}-never", "unanswerable", ticker, name,
                    f"What was {name}'s {words} for its latest fiscal year?",
                    {"refuse": True, "reason": "the company does not report this figure"}))
    return questions


def write(questions: list[Question], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"description": "Generated from XBRL tags; values exact. See questions.py.",
                   "questions": [asdict(q) for q in questions]}, fh, indent=1, ensure_ascii=False)


def main(argv=None) -> int:
    import argparse
    from collections import Counter
    ap = argparse.ArgumentParser(description="generate the answer key from the fact store")
    ap.add_argument("--db", help="a SQLite file; by default Postgres (FIN_DATABASE_URL) or data/facts.db")
    ap.add_argument("--out", default="data/questions.json")
    args = ap.parse_args(argv)
    from . import db
    qs = generate(db.facts_connection(args.db))
    write(qs, args.out)
    print(f"{len(qs)} questions -> {args.out}: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(q.kind for q in qs).items())))
    scales = Counter(q.scale for q in qs if q.scale is not None)
    print("printed scale (0=units, 3=thousands, 6=millions, 9=billions):", dict(sorted(scales.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
