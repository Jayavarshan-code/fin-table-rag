"""Ask one question and see the answer with the exact fact behind it.

  python -m fin_table_rag.demo "How did Apple's net income change in its latest fiscal year?"
  python -m fin_table_rag.demo --compare "What was Microsoft's revenue in its latest fiscal year?"

--compare also runs the plain text-chunk RAG baseline on the same question (builds its index from the embedding cache first).
Needs a running Ollama (OLLAMA_BASE_URL) and data/facts.db.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys

from .ollama import Chat, Embedder, OllamaError
from .tablerag import Facts, answer, dollars, when


def show_table_aware(question: str, facts: Facts, chat) -> None:
    reply, trace = answer(question, facts, chat)
    print("TABLE-AWARE")
    if not reply.get("answerable"):
        print(f"  refused: {trace.get('refusal')}")
        return
    print(f"  {reply['quote']}")
    for ev in reply["evidence"]:
        print(f"  evidence: {ev['concept']} = {ev['printed']} (scale 10^{ev['scale']}), {'period ended' if when(trace['plan']) != 'as of' else 'as of'} {ev['period_end']}")
        print(f"            row \"{ev['row_label']}\" in table \"{(ev['table_title'] or '')[:60]}\", filing {ev['accession']}")
    how = "picked by code (one row printed under exactly this name)" if trace.get("auto_picked") else "picked by the model from the candidates"
    print(f"  line item {how}; plan: {trace['plan']['kind']} of {trace['plan']['items']}")
    print(f"  verifier: {'passed' if trace.get('verified') else 'not verified'} (cited facts re-read from the store, numbers recomputed)")


def show_baseline(question: str, facts: Facts, chat) -> None:
    from .baseline import SYSTEM, build_prompt, make_index, parse_reply
    from .tablerag import resolve_company
    print("\nPLAIN TEXT-CHUNK RAG (baseline)")
    company = resolve_company(facts, question)
    embedder = Embedder()
    index = make_index(facts.conn, embedder, say=lambda *_: None)
    passages = index.search(company[0] if company else "", embedder.queries([question])[0], 6)
    reply = parse_reply(chat.complete(SYSTEM, build_prompt(question, passages)))
    if not reply:
        print("  unusable reply")
        return
    shown = {k: reply[k] for k in ("answerable", "value_usd", "previous_value_usd", "percent_change", "ratio") if reply.get(k) is not None}
    print(f"  {shown}")
    if isinstance(reply.get("value_usd"), (int, float)):
        print(f"  (read as {dollars(reply['value_usd'])}; compare with the exact figure above)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--db", help="a SQLite file; by default Postgres (FIN_DATABASE_URL) or data/facts.db")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args(argv)
    from . import db
    facts = Facts(db.facts_connection(args.db))
    chat = Chat()
    print(f"Q: {args.question}\n")
    try:
        show_table_aware(args.question, facts, chat)
        if args.compare:
            show_baseline(args.question, facts, chat)
    except OllamaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
