"""Build the fact store from filings already downloaded (read-only): `python -m fin_table_rag.build`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import db, store
from .ixbrl import parse_filing

DEFAULT_RAW = Path(os.environ.get("FIN_RAW_DIR", r"C:\Users\varshan\sec-risk-diff\data\raw"))
DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "JPM", "GS", "KO", "WMT", "PFE", "DUK", "CAT", "PLD", "NFLX"]


def company_dirs(raw: Path) -> dict[str, tuple[Path, dict]]:
    out = {}
    for meta in sorted(raw.glob("*/company.json")):
        info = json.loads(meta.read_text(encoding="utf-8"))
        for ticker in info.get("tickers") or []:
            out[ticker.upper()] = (meta.parent, info)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default=str(DEFAULT_RAW))
    ap.add_argument("--db", help="a SQLite file; by default Postgres (FIN_DATABASE_URL) or data/facts.db")
    ap.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS)
    ap.add_argument("--all", action="store_true", help="every company in the raw folder, not just the default 12")
    args = ap.parse_args(argv)
    raw = Path(args.raw)
    companies = company_dirs(raw)
    if args.all:
        # one ticker per company: a company lists several symbols (GS, GS-PC, GS-PD for its preferred shares), and parsing a
        # filing under each would relabel it with the last one. Prefer a plain symbol, else the first listed.
        by_folder: dict[str, list[str]] = {}
        for t, (folder, _) in companies.items():
            by_folder.setdefault(folder.name, []).append(t)
        args.tickers = sorted(min(ts, key=lambda t: ("-" in t, len(t), t)) for ts in by_folder.values())
    conn = db.facts_connection(args.db)
    total = 0
    for ticker in args.tickers:
        if ticker.upper() not in companies:
            print(f"{ticker}: not in {raw}", file=sys.stderr)
            continue
        folder, info = companies[ticker.upper()]
        for filing in sorted(p for p in folder.iterdir() if p.is_dir()):
            docs = [d for d in filing.glob("*") if d.is_file() and not d.name.endswith(".meta.json")]
            for doc in docs[:1]:
                parsed = parse_filing(doc)
                n = store.add_filing(conn, accession=filing.name, cik=folder.name, ticker=ticker.upper(),
                                     company=info.get("name"), source=str(doc), facts=parsed.facts)
                total += n
                print(f"{ticker} {filing.name}: {n} facts, skipped {parsed.skipped}")
    print(f"{total} facts stored in {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
