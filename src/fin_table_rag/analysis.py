"""Phase 4: where does the table-aware system go wrong, and does its verifier catch what it should?

  python -m fin_table_rag.analysis errors  --questions data/questions.json --out data/tablerag.jsonl
  python -m fin_table_rag.analysis verifier --out data/tablerag.jsonl          (no model: injects errors into stored answers)

errors   sorts every miss by cause, using only the stored trace and the exact gold values:
           refused_answerable   the system declined a question it could have answered (reason shown)
           not_refused          an unanswerable question that got an answer
           wrong_period         the value is the right figure for a different period than the one asked
           wrong_line_item      the value matches no period of the chosen line item (so a different line item was meant)
           arithmetic           both values right, change or margin wrong (should never happen: code computes it)
verifier injects four kinds of error into answers that were correct and counts how many the verifier rejects.
"""

from __future__ import annotations

import argparse
import copy
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from . import score as scoring
from .tablerag import Facts, verify


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def classify(question: dict, row: dict) -> str | None:
    """None for a correct row, otherwise the cause of the miss."""
    if row["correct"]:
        return None
    gold, kind, reply, trace = question["gold"], question["kind"], row["reply"] or {}, row.get("trace") or {}
    if kind == "unanswerable":
        return "not_refused"
    if row["refused"]:
        reason = (trace.get("refusal") or "refused")
        for key in ("no reported figure", "no figure for", "the two figures", "verification failed", "does not name", "could not understand",
                    "asks about the future", "no earlier period"):
            if reason.startswith(key):
                return f"refused_answerable: {key}"
        return "refused_answerable: other"
    value = reply.get("value_usd")
    if kind == "ratio":
        return "wrong_line_item"
    if value is not None and scoring.value_ok(value, gold["value"], question.get("scale")):
        prev_ok = scoring.value_ok(reply.get("previous_value_usd"), gold.get("previous_value", 0), question.get("scale"))
        return "arithmetic" if prev_ok else "wrong_period"
    return "wrong_line_item"


def errors(questions_path: Path, out_path: Path) -> str:
    qs = {q["id"]: q for q in json.loads(questions_path.read_text(encoding="utf-8"))["questions"]}
    rows = load(out_path)
    causes: Counter = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        cause = classify(qs[r["id"]], r)
        if cause:
            causes[cause] += 1
            if len(examples[cause]) < 3:
                t = r.get("trace") or {}
                examples[cause].append(f"{r['id']}: {qs[r['id']]['question'][:80]} -> chose {t.get('chosen')} / {(t.get('refusal') or '')[:60]}")
    lines = [f"{len(rows)} answers, {sum(causes.values())} misses", ""]
    for cause, n in causes.most_common():
        lines.append(f"{n:4}  {cause}")
        lines += [f"        e.g. {e}" for e in examples[cause]]
    # which companies the misses come from, to see whether one filing's quirks explain several
    by_company = Counter(qs[r["id"]]["ticker"] for r in rows if classify(qs[r["id"]], r))
    lines += ["", "misses by company: " + ", ".join(f"{t} {n}" for t, n in by_company.most_common())]
    return "\n".join(lines)


MUTATIONS = {
    "unit slip (value / 1000)": lambda r: r.update(value_usd=r["value_usd"] / 1000),
    "value off by 1%": lambda r: r.update(value_usd=r["value_usd"] * 1.01),
    "wrong period cited": lambda r: r["evidence"][0].update(period_end="1999-12-31"),
    "cited fact does not exist": lambda r: r["evidence"][0].update(fact=10 ** 9),
}


def verifier(facts: Facts, out_path: Path) -> str:
    """Take answers that were correct, corrupt each in four ways, and count how many corruptions the verifier rejects."""
    rows = [r for r in load(out_path) if r["correct"] and r["kind"] in ("lookup", "change") and (r["reply"] or {}).get("evidence")]
    caught: Counter = Counter()
    clean_ok = 0
    for r in rows:
        reply = r["reply"]
        plan = r["trace"]["plan"]
        ticker = r["trace"]["ticker"]
        clean_ok += not verify(facts, ticker, plan, copy.deepcopy(reply))
        for name, mutate in MUTATIONS.items():
            bad = copy.deepcopy(reply)
            mutate(bad)
            caught[name] += bool(verify(facts, ticker, plan, bad))
    n = len(rows)
    lines = [f"{n} correct answers used; the unchanged answers pass the verifier in {clean_ok} of {n} cases", ""]
    lines += [f"{name:30} rejected {caught[name]:4} of {n}" for name in MUTATIONS]
    lines += ["", "The verifier checks the cited facts against the store; it cannot tell that the model picked the wrong line item, "
                  "only that the answer is not what the cited fact says. That is the error analysis' job."]
    return "\n".join(lines)


SETS = [("original 12 companies (generated; tuned on)", "data/questions_12.json", "data/tablerag_v2.jsonl", None),
        ("48 companies (generated; held out at first, later tuned on)", "data/questions_new.json", "data/tablerag_new_v2.jsonl", None),
        ("hand-worded 35 (tuned after seeing misses)", "data/handset.json", "data/tablerag_hand_v2.jsonl", None),
        ("45 companies (generated; CLEAN TEST, never tuned on)", "data/questions_batch3.json", "data/tablerag_batch3.jsonl", None)]


def _money(x) -> str:
    return "" if x is None else f"{x:,.0f}"


def export(dest: Path) -> int:
    """One spreadsheet of every question with the exact answer, the system's answer, the verdict and the cited row."""
    import csv

    header = ["set", "id", "ticker", "company", "kind", "question", "exact_answer", "system_answer", "verdict", "miss_cause",
              "refusal_reason", "line_item_chosen", "chosen_by", "cited_row_label", "cited_table", "filing", "seconds"]
    count = 0
    with dest.open("w", encoding="utf-8-sig", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(header)
        for label, qfile, rfile, alt in SETS:
            qp = Path(qfile)
            rp = Path(alt if alt and Path(alt).exists() else rfile)
            if not qp.exists() or not rp.exists():
                continue
            qs = {q["id"]: q for q in json.loads(qp.read_text(encoding="utf-8"))["questions"]}
            for r in load(rp):
                q = qs.get(r["id"])
                if q is None:
                    continue
                g, rep, t = q["gold"], r.get("reply") or {}, r.get("trace") or {}
                if q["kind"] == "unanswerable":
                    exact = f"refuse ({g.get('reason', '')})"
                elif q["kind"] == "ratio":
                    exact = f"{g['value']:.4f} ({100 * g['value']:.2f}%)"
                elif q["kind"] == "change":
                    exact = f"{_money(g['value'])} vs {_money(g['previous_value'])}; change {g['percent_change']:+.2f}%"
                else:
                    exact = _money(g["value"])
                if r.get("error"):
                    system = "ERROR: " + r["error"][:60]
                elif not rep.get("answerable"):
                    system = "refused"
                elif q["kind"] == "ratio":
                    system = f"{rep['ratio']:.4f}"
                elif q["kind"] == "change":
                    system = f"{_money(rep.get('value_usd'))} vs {_money(rep.get('previous_value_usd'))}; change {rep.get('percent_change') or 0:+.2f}%"
                else:
                    system = _money(rep.get("value_usd"))
                cause = classify(q, r)
                ev = (rep.get("evidence") or [{}])[0]
                out.writerow([label, r["id"], q["ticker"], q["company"], q["kind"], q["question"], exact, system,
                              "correct" if r["correct"] else "WRONG", cause or "", t.get("refusal", "") if r["refused"] else "",
                              "; ".join(t.get("chosen") or []), "code (exact row label)" if t.get("auto_picked") else ("model" if t.get("chosen") else ""),
                              ev.get("row_label") or "", (ev.get("table_title") or "")[:70], ev.get("accession") or "", r.get("seconds")])
                count += 1
    return count


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["errors", "verifier", "export"])
    ap.add_argument("--dest", default="data/table_aware_review.csv")
    ap.add_argument("--questions", default="data/questions.json")
    ap.add_argument("--out", default="data/tablerag.jsonl")
    ap.add_argument("--db", help="a SQLite file; by default Postgres (FIN_DATABASE_URL) or data/facts.db")
    args = ap.parse_args(argv)
    if args.cmd == "export":
        print(f"{export(Path(args.dest))} questions written to {args.dest}")
    elif args.cmd == "errors":
        print(errors(Path(args.questions), Path(args.out)))
    else:
        from . import db
        print(verifier(Facts(db.facts_connection(args.db)), Path(args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
