"""The same code runs on Postgres. These tests use a throwaway schema in the database FIN_DATABASE_URL points at, and are
skipped when it is not set (the unit tests need no server)."""

import os
import sqlite3
import uuid

import numpy as np
import pytest

from fin_table_rag import db, migrate, store, tablerag
from fin_table_rag.ixbrl import Fact, Period

pytestmark = pytest.mark.skipif(not os.environ.get("FIN_DATABASE_URL"), reason="FIN_DATABASE_URL is not set")


def fact(concept, value, end, *, start=None, label="row"):
    kind = "duration" if start else "instant"
    return Fact(f"{concept}{end}{value}", concept, value, str(value), 6, None, "iso4217:USD", Period(kind, start, end), (), 0, label, "Statements")


FACTS = [fact("us-gaap:Revenues", 1000.0, "2024-12-31", start="2024-01-01", label="Net revenues"),
         fact("us-gaap:Revenues", 1200.0, "2025-12-31", start="2025-01-01", label="Net revenues"),
         fact("us-gaap:Assets", 5000.0, "2025-12-31", label="Total assets")]


@pytest.fixture()
def pg():
    schema = "t_" + uuid.uuid4().hex[:10]
    conn = db.PgConnection(os.environ["FIN_DATABASE_URL"], schema)
    store.init_schema(conn)
    yield conn, schema
    conn.raw.execute(f'DROP SCHEMA "{schema}" CASCADE')
    conn.raw.commit()
    conn.close()


def test_a_filing_is_stored_replaced_and_read_back_on_postgres(pg):
    conn, _ = pg
    for _ in range(2):  # twice: the second add replaces the first instead of duplicating it
        store.add_filing(conn, accession="0000000001-25-000001", cik="1", ticker="ALP", company="ALPHA CORP", source="x", facts=FACTS)
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 3
    assert conn.execute("SELECT count(*) FROM unique_facts").fetchone()[0] == 3
    concepts = tablerag.Facts(conn).concepts("ALP")
    assert concepts["us-gaap:Revenues"].series["2025-12-31"][0] == 1200.0


def test_migration_copies_a_sqlite_database_with_the_same_ids_and_vectors(pg, tmp_path):
    conn, _ = pg
    lite = store.connect(tmp_path / "f.db")
    store.add_filing(lite, accession="0000000001-25-000001", cik="1", ticker="ALP", company="ALPHA CORP", source="x", facts=FACTS)
    lite.close()
    emb = sqlite3.connect(str(tmp_path / "e.db"))
    emb.execute("CREATE TABLE vectors (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
    vec = np.arange(768, dtype=np.float32)
    emb.execute("INSERT INTO vectors VALUES (?, ?)", ("k1", vec.tobytes()))
    emb.commit()
    emb.close()

    assert migrate.migrate_facts(conn, tmp_path / "f.db")["facts"] == 3
    assert migrate.migrate_facts(conn, tmp_path / "f.db")["facts"] == 0  # repeating it adds nothing
    migrate.migrate_embeddings(conn, tmp_path / "e.db")
    migrate.finish(conn)
    assert migrate.counts(conn) == {"filings": 1, "facts": 3, "unique_facts": 3, "companies": 1}
    assert [r[0] for r in conn.execute("SELECT id FROM facts ORDER BY id")] == [1, 2, 3]
    stored = conn.execute("SELECT vec FROM embedding_cache WHERE key = 'k1'").fetchone()[0]
    assert np.allclose(stored.to_numpy() if hasattr(stored, "to_numpy") else np.asarray(stored), vec)
    store.add_filing(conn, accession="0000000002-25-000001", cik="2", ticker="BET", company="BETA", source="x", facts=FACTS)
    assert conn.execute("SELECT max(id) FROM facts").fetchone()[0] == 6  # new ids continue after the copied ones
