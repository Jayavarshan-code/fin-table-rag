"""Build the fact store from filings already downloaded (read-only): `python -m fin_table_rag.build`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import store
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
    ap.add_argument("--db", default="data/facts.db")
    ap.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS)
    args = ap.parse_args(argv)
    raw = Path(args.raw)
    companies = company_dirs(raw)
    conn = store.connect(args.db)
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
