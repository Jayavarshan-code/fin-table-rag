"""Talk to an Ollama server (local, or a Colab GPU behind a tunnel): OLLAMA_BASE_URL says where."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from pathlib import Path

import httpx
import numpy as np

DEFAULT_URL = "http://localhost:11434"
EMBED_MODEL, CHAT_MODEL = "nomic-embed-text", "qwen3:8b"
DOC_PREFIX, QUERY_PREFIX = "search_document: ", "search_query: "


class OllamaError(RuntimeError):
    pass


def base_url() -> str:
    return os.environ.get("OLLAMA_BASE_URL", DEFAULT_URL).rstrip("/")


def _post(client: httpx.Client, url: str, body: dict) -> dict:
    try:
        response = client.post(url, json=body)
    except httpx.TransportError as exc:
        raise OllamaError(f"could not reach Ollama at {url}: {exc.__class__.__name__} (is the Colab tunnel still up?)") from exc
    if response.status_code != 200:
        raise OllamaError(f"Ollama answered HTTP {response.status_code} at {url}: {response.text[:160]}")
    return response.json()


class Embedder:
    """nomic-embed-text with its document/query prefixes, and a disk cache so a dropped session loses nothing."""

    def __init__(self, cache_path: str | Path | None = None, *, url: str | None = None, batch: int = 32,
                 transport: httpx.BaseTransport | None = None):
        """The cache is a SQLite file if cache_path is given, otherwise the Postgres table when FIN_DATABASE_URL is set,
        otherwise data/embeddings.db."""
        self.url = (url or base_url()) + "/api/embed"
        self.batch = batch
        self._client = httpx.Client(timeout=180.0, transport=transport)
        self._pg = None
        if cache_path is None and os.environ.get("FIN_DATABASE_URL"):
            from .db import PgConnection
            self._pg = PgConnection(os.environ["FIN_DATABASE_URL"])
            self._pg.execute("CREATE TABLE IF NOT EXISTS embedding_cache (key TEXT PRIMARY KEY, vec vector(768) NOT NULL)")
            self._pg.commit()
        else:
            cache_path = Path(cache_path or "data/embeddings.db")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(cache_path))
            self._db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")

    def _lookup(self, keys: list[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        if self._pg is not None:
            for i in range(0, len(keys), 2000):
                for key, vec in self._pg.raw.execute("SELECT key, vec FROM embedding_cache WHERE key = ANY(%s)", (keys[i:i + 2000],)):
                    found[key] = np.asarray(vec.to_numpy() if hasattr(vec, "to_numpy") else vec, dtype=np.float32)
            self._pg.commit()
        else:
            for key in keys:
                row = self._db.execute("SELECT vec FROM vectors WHERE key = ?", (key,)).fetchone()
                if row:
                    found[key] = np.frombuffer(row[0], dtype=np.float32)
        return found

    def _save(self, items: list[tuple[str, np.ndarray]]) -> None:
        if self._pg is not None:
            self._pg.executemany("INSERT INTO embedding_cache (key, vec) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET vec = EXCLUDED.vec", items)
            self._pg.commit()
        else:
            for key, arr in items:
                self._db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?)", (key, arr.tobytes()))
            self._db.commit()

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1((EMBED_MODEL + "\0" + text).encode("utf-8")).hexdigest()

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        keys = {t: self._key(t) for t in dict.fromkeys(texts)}
        cached = self._lookup(list(keys.values()))
        out = {t: cached[k] for t, k in keys.items() if k in cached}
        missing = [t for t in keys if t not in out]
        for i in range(0, len(missing), self.batch):
            batch = missing[i:i + self.batch]
            vectors = _post(self._client, self.url, {"model": EMBED_MODEL, "input": batch})["embeddings"]
            if len(vectors) != len(batch):
                raise OllamaError(f"asked for {len(batch)} embeddings, got {len(vectors)}")
            pairs = []
            for t, v in zip(batch, vectors):
                arr = np.asarray(v, dtype=np.float32)
                out[t] = arr
                pairs.append((keys[t], arr))
            self._save(pairs)  # after every batch: a disconnect keeps the finished batches
        return [out[t] for t in texts]

    def documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack(self._embed([DOC_PREFIX + t for t in texts])) if texts else np.zeros((0, 0), np.float32)

    def queries(self, texts: list[str]) -> np.ndarray:
        return np.vstack(self._embed([QUERY_PREFIX + t for t in texts]))


class Chat:
    """qwen3 through /api/chat: temperature 0, JSON only, no hidden reasoning pass."""

    def __init__(self, model: str = CHAT_MODEL, *, url: str | None = None, num_ctx: int = 16384, max_tokens: int = 700,
                 transport: httpx.BaseTransport | None = None):
        self.model, self.name = model, f"ollama:{model}"
        self.url = (url or base_url()) + "/api/chat"
        self.num_ctx, self.max_tokens = num_ctx, max_tokens
        self._client = httpx.Client(timeout=300.0, transport=transport)

    def complete(self, system: str, user: str) -> str:
        body = {"model": self.model, "stream": False, "format": "json", "think": False,
                "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": self.max_tokens},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        try:
            return _post(self._client, self.url, body)["message"]["content"]
        except KeyError as exc:
            raise OllamaError("Ollama reply had no message content") from exc
