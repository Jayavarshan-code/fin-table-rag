"""The baseline to beat: ordinary text-chunk RAG over the same filings.

Each filing's text (tables flattened one row per line) is cut into 2,400-character chunks, embedded, and the
top k chunks of the question's company go to the model, which answers in JSON. The model reads the numbers,
converts the units and does any arithmetic itself, which is exactly where the table-aware version should win.

  python -m fin_table_rag.baseline run     --questions data/questions.json --out data/baseline.jsonl   (needs Ollama)
  python -m fin_table_rag.baseline report  --out data/baseline.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import db
from . import score as scoring
from .ollama import Chat, Embedder, OllamaError
from .text import chunk_text, filing_text

K = 6

SYSTEM = (
    "You answer questions about a company's SEC filings using ONLY the passages given. Numbers in the passages are often "
    "printed in millions or thousands (look for 'in millions' or 'in thousands' near the table): always convert to US dollars. "
    "If the passages do not contain the figure for the exact period asked, say it is not answerable. Reply with JSON only:\n"
    '{"answerable": true or false, "value_usd": number or null, "previous_value_usd": number or null, '
    '"percent_change": number or null, "ratio": number or null, "quote": "the exact words or row you used"}\n'
    "value_usd is the figure for the period asked; for a change question also give previous_value_usd (the earlier period) "
    "and percent_change in percent (for example 15.1); for a margin question give ratio as a decimal (0.276 for 27.6%) and "
    "leave value_usd null. All amounts are plain numbers in US dollars with no commas or units."
)


class Index:
    """Chunks of every filing of each company, with their vectors; searched by cosine similarity within one company."""

    def __init__(self, conn: sqlite3.Connection, embedder: Embedder, say=print):
        self.chunks: dict[str, list[tuple[str, str]]] = defaultdict(list)  # ticker -> [(accession, text)]
        self.vectors: dict[str, np.ndarray] = {}
        self.embedder = embedder
        for ticker, accession, source in conn.execute("SELECT ticker, accession, source FROM filings ORDER BY ticker, accession"):
            for ch in chunk_text(filing_text(source)):
                self.chunks[ticker].append((accession, ch.text))
        total = sum(len(v) for v in self.chunks.values())
        say(f"{total} chunks from {len(self.chunks)} companies; embedding (cached chunks are skipped)")
        for ticker, items in self.chunks.items():
            vecs = embedder.documents([t for _, t in items])
            self.vectors[ticker] = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
            say(f"  {ticker}: {len(items)} chunks")

    def search(self, ticker: str, query_vec: np.ndarray, k: int = K) -> list[tuple[str, str, float]]:
        if ticker not in self.vectors:       # a company that is not in the filings: nothing to retrieve
            return []
        q = query_vec / np.linalg.norm(query_vec)
        sims = self.vectors[ticker] @ q
        top = np.argsort(-sims)[:k]
        return [(self.chunks[ticker][i][0], self.chunks[ticker][i][1], float(sims[i])) for i in top]


def make_index(facts_db, embedder, say=print):
    """pgvector when Postgres is the store, the in-memory numpy index otherwise."""
    if getattr(facts_db, "dialect", "sqlite") == "postgres":
        from .pgstore import PgIndex, connect
        return PgIndex(connect(), embedder, facts_db, say=say)
    return Index(facts_db, embedder, say=say)


def build_prompt(question: str, passages: list[tuple[str, str, float]]) -> str:
    blocks = [f"[{n}] (filing {acc})\n{text}" for n, (acc, text, _) in enumerate(passages, start=1)]
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def parse_reply(raw: str) -> dict | None:
    """The JSON object in the model's reply, with numbers written as text ("416,161") turned into numbers."""
    try:
        data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    except (ValueError, AttributeError):
        return None
    if not isinstance(data, dict):
        return None
    for key in ("value_usd", "previous_value_usd", "percent_change", "ratio"):
        v = data.get(key)
        if isinstance(v, str):
            cleaned = re.sub(r"[,$%\s]", "", v)
            try:
                data[key] = float(cleaned)
            except ValueError:
                data[key] = None
    return data


def run(questions: list[dict], index: Index, chat, out_path: Path, *, k: int = K, say=print) -> None:
    """Answer every question not already in out_path (one JSON line each), so an interrupted run resumes."""
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [q for q in questions if q["id"] not in done]
    say(f"{len(done)} already answered, {len(todo)} to go")
    qvecs = index.embedder.queries([q["question"] for q in todo]) if todo else []
    with out_path.open("a", encoding="utf-8") as fh:
        for q, qv in zip(todo, qvecs):
            passages = index.search(q["ticker"], qv, k)
            started = time.time()
            try:
                raw = chat.complete(SYSTEM, build_prompt(q["question"], passages))
                error = None
            except OllamaError as exc:
                raw, error = "", str(exc)
            reply = parse_reply(raw)
            result = scoring.score(q, reply) if error is None else {"correct": False, "refused": False, "unit_error": False, "unusable": True}
            fh.write(json.dumps({"id": q["id"], "kind": q["kind"], "scale": q.get("scale"), "reply": reply, "raw": raw[:600],
                                 "error": error, "seconds": round(time.time() - started, 1), "retrieved": [a for a, _, _ in passages],
                                 **result}) + "\n")
            fh.flush()
            if error:
                say(f"stopped on {q['id']}: {error}")
                return


def report(out_path: Path) -> str:
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    lines = [f"{len(rows)} answers from {out_path}", "", f"{'kind':14}{'n':>5}{'correct':>9}{'95% range':>14}{'unit errors':>13}{'wrongly refused':>17}"]

    def line(label, group):
        n, ok = len(group), sum(r["correct"] for r in group)
        if n == 0:
            return f"{label:14}{0:>5}{'-':>9}"
        lo, hi = scoring.wilson(ok, n)
        units = sum(r.get("unit_error", False) for r in group)
        refused = sum(r["refused"] for r in group if r["kind"] != "unanswerable")
        return f"{label:14}{n:>5}{ok / n:>9.2f}{f'{lo:.2f}-{hi:.2f}':>14}{units:>13}{refused:>17}"

    for kind in ("lookup", "change", "ratio", "unanswerable"):
        lines.append(line(kind, [r for r in rows if r["kind"] == kind]))
    lines.append(line("all", rows))
    lines += ["", "by printed scale (lookup and change only):"]
    for sc, label in ((6, "millions"), (3, "thousands")):
        lines.append(line(label, [r for r in rows if r["scale"] == sc and r["kind"] in ("lookup", "change")]))
    bad = [r for r in rows if r.get("error") or r.get("unusable")]
    lines.append(f"\nunusable replies or errors: {len(bad)}; median seconds per answer: {sorted(r['seconds'] for r in rows)[len(rows) // 2] if rows else 0}")
    return "\n".join(x for x in lines if x is not None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--questions", default="data/questions.json")
    r.add_argument("--db", help="a SQLite file; by default Postgres (FIN_DATABASE_URL) or data/facts.db")
    r.add_argument("--out", default="data/baseline.jsonl")
    r.add_argument("-k", type=int, default=K)
    r.add_argument("--limit", type=int, help="answer only the first N questions (a quick check)")
    r.add_argument("--shuffle", type=int, metavar="SEED", help="answer in a fixed random order, so a run stopped early is an unbiased sample")
    p = sub.add_parser("report")
    p.add_argument("--out", default="data/baseline.jsonl")
    args = ap.parse_args(argv)
    if args.cmd == "report":
        print(report(Path(args.out)))
        return 0
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    if args.shuffle is not None:
        import random
        random.Random(args.shuffle).shuffle(questions)
    if args.limit:
        questions = questions[:args.limit]
    try:
        facts_db = db.facts_connection(args.db)
        index = make_index(facts_db, Embedder())
        run(questions, index, Chat(), Path(args.out), k=args.k)
    except OllamaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(report(Path(args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
