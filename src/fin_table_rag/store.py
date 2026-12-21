"""The fact store: one row per tagged number, with its filing, period, unit and place in the document.

Postgres is the main store (see db.py); the same schema also runs on SQLite, which the unit tests and a first look use. Either
can be rebuilt from the raw filings at any time."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable

from .ixbrl import Fact

SCHEMA = """
CREATE TABLE IF NOT EXISTS filings (
  accession TEXT PRIMARY KEY, cik TEXT NOT NULL, ticker TEXT, company TEXT, source TEXT NOT NULL, fact_count INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS facts (
  id INTEGER PRIMARY KEY, accession TEXT NOT NULL REFERENCES filings(accession), element_id TEXT NOT NULL,
  concept TEXT NOT NULL, value REAL NOT NULL, printed TEXT NOT NULL, scale INTEGER NOT NULL, decimals TEXT, unit TEXT NOT NULL,
  period_kind TEXT NOT NULL, period_start TEXT, period_end TEXT, dimensions TEXT NOT NULL, has_dimensions INTEGER NOT NULL,
  table_index INTEGER, row_label TEXT, table_title TEXT);
CREATE INDEX IF NOT EXISTS facts_by_concept ON facts(accession, concept);
CREATE TABLE IF NOT EXISTS unique_facts (
  id INTEGER PRIMARY KEY, accession TEXT NOT NULL, concept TEXT NOT NULL, value REAL NOT NULL, scale INTEGER NOT NULL, unit TEXT NOT NULL,
  period_kind TEXT NOT NULL, period_start TEXT, period_end TEXT, dimensions TEXT NOT NULL, has_dimensions INTEGER NOT NULL,
  occurrences INTEGER NOT NULL, row_labels TEXT, table_titles TEXT);
CREATE INDEX IF NOT EXISTS unique_by_concept ON unique_facts(accession, concept);
CREATE INDEX IF NOT EXISTS unique_by_name ON unique_facts(concept, accession);
CREATE INDEX IF NOT EXISTS facts_by_label ON facts(accession, row_label);
"""

SCHEMA_PG = """
CREATE TABLE IF NOT EXISTS filings (
  accession TEXT PRIMARY KEY, cik TEXT NOT NULL, ticker TEXT, company TEXT, source TEXT NOT NULL, fact_count INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS filings_by_ticker ON filings(ticker);
CREATE TABLE IF NOT EXISTS facts (
  id BIGSERIAL PRIMARY KEY, accession TEXT NOT NULL REFERENCES filings(accession), element_id TEXT NOT NULL,
  concept TEXT NOT NULL, value DOUBLE PRECISION NOT NULL, printed TEXT NOT NULL, scale INTEGER NOT NULL, decimals TEXT, unit TEXT NOT NULL,
  period_kind TEXT NOT NULL, period_start TEXT, period_end TEXT, dimensions TEXT NOT NULL, has_dimensions INTEGER NOT NULL,
  table_index INTEGER, row_label TEXT, table_title TEXT);
CREATE INDEX IF NOT EXISTS facts_by_concept ON facts(accession, concept);
CREATE TABLE IF NOT EXISTS unique_facts (
  id BIGINT PRIMARY KEY, accession TEXT NOT NULL, concept TEXT NOT NULL, value DOUBLE PRECISION NOT NULL, scale INTEGER NOT NULL,
  unit TEXT NOT NULL, period_kind TEXT NOT NULL, period_start TEXT, period_end TEXT, dimensions TEXT NOT NULL,
  has_dimensions INTEGER NOT NULL, occurrences INTEGER NOT NULL, row_labels TEXT, table_titles TEXT);
CREATE INDEX IF NOT EXISTS unique_by_concept ON unique_facts(accession, concept);
CREATE INDEX IF NOT EXISTS unique_by_name ON unique_facts(concept, accession)
"""


def init_schema(conn) -> None:
    """Create the tables if they are missing (either database)."""
    if getattr(conn, "dialect", "sqlite") == "postgres":
        conn.executescript(SCHEMA_PG)
    else:
        conn.executescript(SCHEMA)


def connect(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.executescript(SCHEMA)
    return conn


def add_filing(conn, *, accession: str, cik: str, ticker: str | None, company: str | None,
               source: str, facts: Iterable[Fact]) -> int:
    """Replace this filing's facts. Returns how many were stored."""
    facts = list(facts)
    conn.execute("DELETE FROM facts WHERE accession = ?", (accession,))
    conn.execute("DELETE FROM filings WHERE accession = ?", (accession,))
    conn.execute("INSERT INTO filings VALUES (?,?,?,?,?,?)", (accession, cik, ticker, company, source, len(facts)))
    conn.executemany(
        "INSERT INTO facts (accession, element_id, concept, value, printed, scale, decimals, unit, period_kind, period_start,"
        " period_end, dimensions, has_dimensions, table_index, row_label, table_title) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(accession, f.element_id, f.concept, f.value, f.text, f.scale, f.decimals, f.unit, f.period.kind, f.period.start,
          f.period.end, json.dumps(f.dimensions), int(bool(f.dimensions)), f.table_index, f.row_label, f.table_title) for f in facts])
    conn.execute("DELETE FROM unique_facts WHERE accession = ?", (accession,))
    # the same number is often printed in several tables: keep one row per (concept, period, breakdown, unit, value),
    # remembering how many times and under which labels it appeared
    conn.execute("""INSERT INTO unique_facts (id, accession, concept, value, scale, unit, period_kind, period_start, period_end, dimensions,
        has_dimensions, occurrences, row_labels, table_titles)
        SELECT MIN(id), accession, concept, value, MIN(scale), unit, period_kind, period_start, period_end, dimensions, has_dimensions,
               COUNT(*), {concat}(DISTINCT row_label{sep}), {concat}(DISTINCT table_title{sep})
        FROM facts WHERE accession = ?
        GROUP BY accession, concept, value, unit, period_kind, period_start, period_end, dimensions, has_dimensions""".format(
        concat="STRING_AGG" if getattr(conn, "dialect", "sqlite") == "postgres" else "GROUP_CONCAT",
        sep=", ','" if getattr(conn, "dialect", "sqlite") == "postgres" else ""), (accession,))
    conn.commit()
    return len(facts)
