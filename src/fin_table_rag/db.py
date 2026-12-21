"""Where the data lives: Postgres (with pgvector) when FIN_DATABASE_URL is set, otherwise the SQLite files.

Postgres is the main store: filings, facts, the embedding cache and the chunk index all live in one database.
SQLite stays as the fallback so the unit tests and a first look need no server.

The rest of the code was written against sqlite3's small interface (conn.execute(sql, params), ? placeholders, fetchall,
commit). PgConnection gives psycopg that same interface, so queries are written once.

Library code reads only the environment variable; the command-line entry points call load_env() first, which fills it
from .env. That keeps a test run from touching the real database by accident.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

DEFAULT_SQLITE = "data/facts.db"


def load_env(env_file: str | Path = ".env") -> None:
    """Put FIN_DATABASE_URL from .env into the environment (never overriding a value already set)."""
    path = Path(env_file)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("FIN_DATABASE_URL=") and "FIN_DATABASE_URL" not in os.environ:
                os.environ["FIN_DATABASE_URL"] = line.split("=", 1)[1].strip()


def url() -> str | None:
    return os.environ.get("FIN_DATABASE_URL") or None


class PgConnection:
    """psycopg connection with sqlite3's calling style. `raw` is the psycopg connection (pgvector types registered)."""

    dialect = "postgres"

    def __init__(self, conninfo: str, schema: str | None = None):
        import psycopg
        from pgvector.psycopg import register_vector

        self.raw = psycopg.connect(conninfo)
        self.raw.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self.raw.commit()
        if schema:
            self.raw.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
            self.raw.execute(f'SET search_path TO "{schema}", public')
            self.raw.commit()
        register_vector(self.raw)

    @staticmethod
    def _sql(sql: str) -> str:
        return sql.replace("%", "%%").replace("?", "%s")

    def execute(self, sql: str, params=()):
        return self.raw.execute(self._sql(sql), params)

    def executemany(self, sql: str, rows):
        with self.raw.cursor() as cur:
            cur.executemany(self._sql(sql), list(rows))

    def executescript(self, script: str) -> None:
        for statement in script.split(";"):
            if statement.strip():
                self.raw.execute(statement)
        self.raw.commit()

    def commit(self) -> None:
        self.raw.commit()

    def rollback(self) -> None:
        self.raw.rollback()

    def close(self) -> None:
        self.raw.close()


def open_facts(path: str | Path | None = None, *, schema: str | None = None):
    """The fact store: the SQLite file at `path` if one is named, else Postgres when configured, else data/facts.db."""
    from . import store

    if path is None and url():
        conn = PgConnection(url(), schema)
        store.init_schema(conn)
        return conn
    return store.connect(path or DEFAULT_SQLITE)


def facts_connection(path: str | Path | None = None):
    """Entry-point helper: like open_facts, after reading .env."""
    load_env()
    return open_facts(path)
