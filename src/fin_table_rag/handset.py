"""Questions worded the way people ask them, with answers still read from the tags.

The generated questions repeat one phrasing, so any system tuned to it looks better than it is. Here each
question is written by hand in different words ("how much cash does ... hold", "did ... go up or down"), and
only the answer is looked up: each spec names the company, the figure (concepts in priority order) and which
year, and the value comes from the fact store, so nobody types a number."""

from __future__ import annotations

import sqlite3

from .questions import METRICS, Question, _date, _series

# (ticker, question text, metric key, which period: "latest" | "prior", kind)
SPECS = [
    ("MSFT", "How much revenue did Microsoft book in its most recent fiscal year?", "revenue", "latest", "lookup"),
    ("MSFT", "What was Microsoft's bottom line the year before that?", "net_income", "prior", "lookup"),
    ("AAPL", "How much cash does Apple have on hand at the latest year end?", "cash", "latest", "lookup"),
    ("AAPL", "What's the size of Apple's balance sheet, in total assets, at its latest fiscal year end?", "total_assets", "latest", "lookup"),
    ("NVDA", "What did Nvidia earn from operations in its latest fiscal year?", "operating_income", "latest", "lookup"),
    ("NVDA", "How much gross profit did Nvidia make in the latest year?", "gross_profit", "latest", "lookup"),
    ("WMT", "Walmart's total sales for its latest fiscal year?", "revenue", "latest", "lookup"),
    ("WMT", "How much does Walmart owe in total liabilities at the latest year end?", "total_liabilities", "latest", "lookup"),
    ("KO", "What cash did Coca-Cola generate from operating activities last fiscal year?", "operating_cash_flow", "latest", "lookup"),
    ("KO", "What is the shareholders' equity of Coca-Cola at the end of its latest year?", "equity", "latest", "lookup"),
    ("PFE", "Pfizer's net profit for the latest fiscal year?", "net_income", "latest", "lookup"),
    ("CAT", "How much did Caterpillar take in as revenue in its latest fiscal year?", "revenue", "latest", "lookup"),
    ("DUK", "What are Duke Energy's total assets at the end of the latest fiscal year?", "total_assets", "latest", "lookup"),
    ("GS", "How much equity do Goldman Sachs' shareholders hold at its latest year end?", "equity", "latest", "lookup"),
    ("JPM", "What was JPMorgan's net income in its latest fiscal year?", "net_income", "latest", "lookup"),
    ("NFLX", "How much revenue did Netflix report for its latest fiscal year?", "revenue", "latest", "lookup"),
    ("NFLX", "What was Netflix's operating income in the latest year?", "operating_income", "latest", "lookup"),
    ("PLD", "What are Prologis' total assets at its most recent year end?", "total_assets", "latest", "lookup"),
    ("PLD", "How much did Prologis earn in net income in the latest fiscal year?", "net_income", "latest", "lookup"),
    ("AAPL", "Did Apple's revenue grow or shrink in its latest fiscal year, and by how much?", "revenue", "latest", "change"),
    ("MSFT", "How much more or less did Microsoft earn in net income than the year before?", "net_income", "latest", "change"),
    ("NVDA", "By what percentage did Nvidia's revenue move in the latest fiscal year?", "revenue", "latest", "change"),
    ("WMT", "Has Walmart's cash balance gone up or down since the prior year end, and by how much?", "cash", "latest", "change"),
    ("KO", "How did Coca-Cola's total assets change compared with the prior year end?", "total_assets", "latest", "change"),
    ("NFLX", "Is Netflix's operating income higher than a year earlier, and by how much?", "operating_income", "latest", "change"),
    ("CAT", "What happened to Caterpillar's revenue versus the previous fiscal year?", "revenue", "latest", "change"),
    ("PFE", "Did Pfizer's net income rise or fall from the prior year, and by what percent?", "net_income", "latest", "change"),
    ("AAPL", "What profit margin did Apple earn in its latest fiscal year?", "net_margin", "latest", "ratio"),
    ("MSFT", "What share of Microsoft's revenue turned into net income last fiscal year?", "net_margin", "latest", "ratio"),
    ("NFLX", "What was Netflix's net margin in its latest year?", "net_margin", "latest", "ratio"),
    ("CAT", "How profitable was Caterpillar last year, as net income over revenue?", "net_margin", "latest", "ratio"),
    ("AAPL", "What will Apple's revenue be in fiscal 2031?", None, None, "unanswerable"),
    ("KO", "What was Coca-Cola's net income in fiscal 1998?", None, None, "unanswerable"),
    ("JPM", "What was JPMorgan's gross profit in the latest year?", None, None, "unanswerable"),
    ("TSLA", "How much cash did Tesla have at its latest year end?", None, None, "unanswerable"),
    ("DUK", "What was Duke Energy's revenue from selling electric vehicles?", None, None, "unanswerable"),
]


def build(conn: sqlite3.Connection) -> list[Question]:
    names = dict(conn.execute("SELECT DISTINCT ticker, company FROM filings"))
    out: list[Question] = []
    for n, (ticker, text, metric, which, kind) in enumerate(SPECS, start=1):
        qid = f"hand-{n:02d}-{ticker}"
        if kind == "unanswerable":
            out.append(Question(qid, kind, ticker, names.get(ticker, ticker), text,
                                {"refuse": True, "reason": "not in the filings"}))
            continue
        if metric == "net_margin":
            a, b = _series(conn, ticker, "net_income"), _series(conn, ticker, "revenue")
            ends = sorted(set(a) & set(b), reverse=True)
            if not ends:
                continue
            e = ends[0]
            out.append(Question(qid, kind, ticker, names[ticker], text,
                                {"value": a[e][0] / b[e][0], "period_end": e}, max(a[e][1], b[e][1])))
            continue
        series = _series(conn, ticker, metric)
        ends = sorted(series, reverse=True)
        idx = 1 if which == "prior" else 0
        if len(ends) <= idx or (kind == "change" and len(ends) < 2):
            continue
        end = ends[idx]
        value, scale, _ = series[end]
        if kind == "lookup":
            out.append(Question(qid, kind, ticker, names[ticker], text, {"value": value, "unit": "USD", "period_end": end}, scale))
        else:
            prev = ends[idx + 1]
            pv = series[prev][0]
            out.append(Question(qid, kind, ticker, names[ticker], text,
                                {"value": value, "previous_value": pv, "change": value - pv,
                                 "percent_change": None if pv == 0 else 100.0 * (value - pv) / abs(pv),
                                 "unit": "USD", "period_end": end, "previous_period_end": prev}, scale))
    return out


def main(argv=None) -> int:
    import argparse
    from collections import Counter
    from .questions import write
    ap = argparse.ArgumentParser(description="the hand-worded question set (answers read from the fact store)")
    ap.add_argument("--db", help="a SQLite file; by default Postgres (FIN_DATABASE_URL) or data/facts.db")
    ap.add_argument("--out", default="data/handset.json")
    args = ap.parse_args(argv)
    from . import db
    qs = build(db.facts_connection(args.db))
    write(qs, args.out)
    print(f"{len(qs)} of {len(SPECS)} hand-worded questions -> {args.out}: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(q.kind for q in qs).items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
