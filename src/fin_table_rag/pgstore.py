"""pgvector backend for the baseline's chunk index: same interface as baseline.Index, vectors live in Postgres.

  python -m fin_table_rag.pgstore build     (chunks every filing, embeds with the cached Embedder, loads Postgres)
  python -m fin_table_rag.pgstore check     (compares pgvector's top-k with the in-memory numpy search)

The connection string comes from FIN_DATABASE_URL (environment or .env), e.g.
postgresql://user:password@127.0.0.1:5443/fintable. Create the database once with CREATE DATABASE fintable;
the schema, the vector extension and the HNSW index are created here.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np

from .ollama import Embedder
from .text import chunk_text, filing_text

DIMENSIONS = 768  # nomic-embed-text

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS fin_chunks (
    ticker     text    NOT NULL,
    accession  text    NOT NULL,
    ordinal    integer NOT NULL,
    text       text    NOT NULL,
    embedding  vector({DIMENSIONS}) NOT NULL,
    PRIMARY KEY (accession, ordinal)
);
CREATE INDEX IF NOT EXISTS fin_chunks_ticker ON fin_chunks (ticker);
CREATE INDEX IF NOT EXISTS fin_chunks_embedding ON fin_chunks USING hnsw (embedding vector_cosine_ops);
"""


def database_url(env_file: str | Path = ".env") -> str:
    url = os.environ.get("FIN_DATABASE_URL")
    if not url and Path(env_file).exists():
        for line in Path(env_file).read_text(encoding="utf-8").splitlines():
            if line.startswith("FIN_DATABASE_URL="):
                url = line.split("=", 1)[1].strip()
    if not url:
        raise RuntimeError("FIN_DATABASE_URL is not set (environment or .env), e.g. postgresql://user:password@127.0.0.1:5443/fintable")
    return url


def connect(url: str | None = None):
    import psycopg  # imported here so the numpy-only baseline works without the optional dependency
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(url or database_url(), autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")  # must exist before the type can be registered
    register_vector(conn)
    return conn


def filing_chunks(facts_db: sqlite3.Connection) -> dict[str, list[tuple[str, str]]]:
    """ticker -> [(accession, chunk text)], the same chunks baseline.Index builds."""
    chunks: dict[str, list[tuple[str, str]]] = {}
    for ticker, accession, source in facts_db.execute("SELECT ticker, accession, source FROM filings ORDER BY ticker, accession"):
        chunks.setdefault(ticker, []).extend((accession, ch.text) for ch in chunk_text(filing_text(source)))
    return chunks


class PgIndex:
    """Drop-in for baseline.Index: search(ticker, query_vec, k) -> [(accession, text, cosine similarity)]."""

    def __init__(self, conn, embedder: Embedder, facts_db: sqlite3.Connection, say=print):
        self.conn = conn
        self.embedder = embedder
        conn.execute(SCHEMA)
        chunks = filing_chunks(facts_db)
        say(f"{sum(len(v) for v in chunks.values())} chunks from {len(chunks)} companies; loading into pgvector")
        for ticker, items in chunks.items():
            have = {(a, o) for a, o in conn.execute("SELECT accession, ordinal FROM fin_chunks WHERE ticker = %s", (ticker,))}
            ordinals: dict[str, int] = {}
            rows = []
            for accession, text in items:
                n = ordinals[accession] = ordinals.get(accession, -1) + 1
                rows.append((accession, n, text))
            todo = [r for r in rows if (r[0], r[1]) not in have]
            if todo:
                vecs = embedder.documents([t for _, _, t in todo])
                vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO fin_chunks (ticker, accession, ordinal, text, embedding) VALUES (%s, %s, %s, %s, %s) "
                        "ON CONFLICT (accession, ordinal) DO UPDATE SET text = EXCLUDED.text, embedding = EXCLUDED.embedding",
                        [(ticker, a, o, t, v) for (a, o, t), v in zip(todo, vecs)])
            say(f"  {ticker}: {len(rows)} chunks ({len(todo)} new)")

    def search(self, ticker: str, query_vec: np.ndarray, k: int = 6) -> list[tuple[str, str, float]]:
        q = query_vec / np.linalg.norm(query_vec)
        rows = self.conn.execute(
            "SELECT accession, text, 1 - (embedding <=> %s) FROM fin_chunks WHERE ticker = %s ORDER BY embedding <=> %s LIMIT %s",
            (q, ticker, q, k)).fetchall()
        return [(a, t, float(s)) for a, t, s in rows]


def check(facts_db: sqlite3.Connection, conn, embedder: Embedder, questions: list[dict], k: int = 6) -> tuple[int, int]:
    """How many questions get the same top-k chunk set from pgvector (HNSW, approximate) as from exact numpy search."""
    from .baseline import Index

    exact = Index(facts_db, embedder, say=lambda *_: None)
    pg = PgIndex(conn, embedder, facts_db, say=lambda *_: None)
    qvecs = embedder.queries([q["question"] for q in questions])
    same = 0
    for q, qv in zip(questions, qvecs):
        a = {t for _, t, _ in exact.search(q["ticker"], qv, k)}
        b = {t for _, t, _ in pg.search(q["ticker"], qv, k)}
        same += a == b
    return same, len(questions)


def main(argv=None) -> int:
    import json

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "check"])
    ap.add_argument("--db", default="data/facts.db")
    ap.add_argument("--questions", default="data/questions.json")
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args(argv)
    facts_db = sqlite3.connect(args.db)
    embedder = Embedder()
    try:
        conn = connect()
        if args.cmd == "build":
            PgIndex(conn, embedder, facts_db)
            n = conn.execute("SELECT count(*) FROM fin_chunks").fetchone()[0]
            print(f"fin_chunks holds {n} rows")
        else:
            questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"][:args.limit]
            same, total = check(facts_db, conn, embedder, questions)
            print(f"pgvector top-6 equals exact numpy top-6 for {same} of {total} questions")
    except Exception as exc:  # connection, missing extension, missing config: one readable line
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
