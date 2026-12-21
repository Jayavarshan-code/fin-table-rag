"""Copy the SQLite files into Postgres, so Postgres can be the main store.

  python -m fin_table_rag.migrate --facts data/facts.db data/facts_batch3.db --embeddings data/embeddings.db

What moves: filings, facts, unique_facts (all from the fact databases) and the embedding cache. Nothing is parsed or
embedded again. The SQLite files are left untouched and stay usable as a fallback.

Safe to repeat: a filing already in Postgres is skipped, and embeddings already there are kept. Fact ids from the first
file are kept as they are (stored answers cite them). Ids from a later file are shifted past the highest id already in
Postgres, so two files never collide; unique_facts ids are shifted the same way, because they are ids of facts rows.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np

from . import db, store

FILING_COLS = ["accession", "cik", "ticker", "company", "source", "fact_count"]
FACT_COLS = ["id", "accession", "element_id", "concept", "value", "printed", "scale", "decimals", "unit", "period_kind",
             "period_start", "period_end", "dimensions", "has_dimensions", "table_index", "row_label", "table_title"]
UNIQUE_COLS = ["id", "accession", "concept", "value", "scale", "unit", "period_kind", "period_start", "period_end",
               "dimensions", "has_dimensions", "occurrences", "row_labels", "table_titles"]
BATCH = 20_000


def _copy(pg, table: str, cols: list[str], rows) -> int:
    """Stream rows into a Postgres table with COPY (much faster than INSERT)."""
    n = 0
    with pg.raw.cursor() as cur, cur.copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as copy:
        for row in rows:
            copy.write_row(row)
            n += 1
    return n


def _shifted(rows, offset: int):
    for row in rows:
        yield (row[0] + offset, *row[1:])


def migrate_facts(pg, sqlite_path: Path) -> dict:
    src = sqlite3.connect(str(sqlite_path))
    have = {r[0] for r in pg.execute("SELECT accession FROM filings")}
    todo = [r for r in src.execute(f"SELECT {', '.join(FILING_COLS)} FROM filings") if r[0] not in have]
    if not todo:
        return {"filings": 0, "facts": 0, "unique_facts": 0}
    accessions = [r[0] for r in todo]
    offset = pg.execute("SELECT COALESCE(MAX(id), 0) FROM facts").fetchone()[0] if have else 0
    _copy(pg, "filings", FILING_COLS, todo)
    marks = ",".join("?" * len(accessions))
    facts = _copy(pg, "facts", FACT_COLS, _shifted(
        src.execute(f"SELECT {', '.join(FACT_COLS)} FROM facts WHERE accession IN ({marks}) ORDER BY id", accessions), offset))
    unique = _copy(pg, "unique_facts", UNIQUE_COLS, _shifted(
        src.execute(f"SELECT {', '.join(UNIQUE_COLS)} FROM unique_facts WHERE accession IN ({marks}) ORDER BY id", accessions), offset))
    pg.commit()
    return {"filings": len(todo), "facts": facts, "unique_facts": unique}


def migrate_embeddings(pg, sqlite_path: Path) -> int:
    pg.execute("CREATE TABLE IF NOT EXISTS embedding_cache (key TEXT PRIMARY KEY, vec vector(768) NOT NULL)")
    pg.commit()
    src = sqlite3.connect(str(sqlite_path))
    total, batch = 0, []

    def flush():
        nonlocal total
        if batch:
            pg.executemany("INSERT INTO embedding_cache (key, vec) VALUES (?, ?) ON CONFLICT (key) DO NOTHING", batch)
            pg.commit()
            total += len(batch)
            batch.clear()

    for key, blob in src.execute("SELECT key, vec FROM vectors"):
        batch.append((key, np.frombuffer(blob, dtype=np.float32)))
        if len(batch) >= 1000:
            flush()
    flush()
    return total


def finish(pg) -> None:
    """Point the id sequence past the copied ids, so the next filing added gets a fresh one."""
    pg.execute("SELECT setval(pg_get_serial_sequence('facts', 'id'), (SELECT COALESCE(MAX(id), 1) FROM facts))")
    pg.execute("ANALYZE")
    pg.commit()


def counts(pg) -> dict:
    out = {t: pg.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("filings", "facts", "unique_facts")}
    out["companies"] = pg.execute("SELECT count(DISTINCT ticker) FROM filings").fetchone()[0]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--facts", nargs="*", default=["data/facts.db", "data/facts_batch3.db"], help="SQLite fact databases, in this order")
    parser.add_argument("--embeddings", default="data/embeddings.db", help="SQLite embedding cache ('' to skip)")
    args = parser.parse_args()
    db.load_env()
    if not db.url():
        raise SystemExit("FIN_DATABASE_URL is not set (put it in .env)")
    pg = db.PgConnection(db.url())
    store.init_schema(pg)
    for path in args.facts:
        moved = migrate_facts(pg, Path(path))
        print(f"{path}: copied {moved['filings']} filings, {moved['facts']:,} facts, {moved['unique_facts']:,} unique facts")
    if args.embeddings:
        print(f"{args.embeddings}: {migrate_embeddings(pg, Path(args.embeddings)):,} vectors read (existing ones kept)")
    finish(pg)
    print("Postgres now holds:", counts(pg))
    n = pg.execute("SELECT count(*) FROM embedding_cache").fetchone()[0] if args.embeddings else 0
    print(f"embedding_cache: {n:,} vectors")


if __name__ == "__main__":
    main()
