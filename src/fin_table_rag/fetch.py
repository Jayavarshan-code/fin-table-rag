"""Download the newest two 10-Ks of more companies into their own folder (a fresh batch for testing).

  python -m fin_table_rag.fetch --raw data/raw_batch3 --tickers ADP AMGN ...

Uses sec-risk-diff's EDGAR client (read only: its code is imported, none of its data is touched). The SEC asks for a
contact in the User-Agent; it is read from SEC_USER_AGENT in the environment or in sec-risk-diff's .env, and never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SIBLING = Path(os.environ.get("SEC_RISK_DIFF_DIR", r"C:\Users\varshan\sec-risk-diff"))


def user_agent() -> str:
    if os.environ.get("SEC_USER_AGENT"):
        return os.environ["SEC_USER_AGENT"]
    env = SIBLING / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("SEC_USER_AGENT="):
                return line.split("=", 1)[1].strip().strip('"')
    raise RuntimeError("SEC_USER_AGENT is not set (environment, or the sec-risk-diff .env)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw_batch3")
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("-n", type=int, default=2, help="filings per company")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(SIBLING / "src"))
    from sec_risk_diff.ingest.edgar import EdgarClient   # noqa: E402

    raw = Path(args.raw)
    client = EdgarClient(user_agent(), raw_dir=raw)
    done = failed = 0
    for ticker in args.tickers:
        try:
            filings = client.latest_10ks(ticker, n=args.n)
            if not filings:
                raise LookupError("no 10-K found")
            for filing in filings:
                client.download(filing)
            info = client.company_info(filings[0].cik)
            (raw / filings[0].cik).mkdir(parents=True, exist_ok=True)
            (raw / filings[0].cik / "company.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            done += 1
            print(f"{ticker}: {len(filings)} filings ({info['name']})")
        except Exception as exc:                      # one company failing must not stop the batch
            failed += 1
            print(f"{ticker}: skipped ({type(exc).__name__}: {str(exc)[:80]})")
    client.close()
    print(f"{done} companies downloaded, {failed} skipped, into {raw}")
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
