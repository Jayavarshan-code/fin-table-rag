"""Re-score the clean test from the files in this folder. No database, no model, no GPU.

  python results/check.py

questions.json holds each question with its exact answer (read from the filing's own tags). answers.jsonl holds what the
system replied. This script applies the scoring rules in src/fin_table_rag/score.py to every pair and prints the table.
Needs only `pip install -e .` (the scoring code uses the standard library).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from fin_table_rag.score import score, wilson

here = Path(__file__).parent / "clean_test"
questions = {q["id"]: q for q in json.loads((here / "questions.json").read_text(encoding="utf-8"))["questions"]}
answers = {}
for line in (here / "answers.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    answers[row["id"]] = row

missing = [i for i in questions if i not in answers]
if missing:
    sys.exit(f"{len(missing)} questions have no answer, e.g. {missing[0]}")

by_kind = defaultdict(lambda: [0, 0, 0, 0])  # n, correct, wrongly refused, unit errors
for qid, q in questions.items():
    s = score(q, answers[qid].get("reply"))
    row = by_kind[q["kind"]]
    row[0] += 1
    row[1] += s["correct"]
    row[2] += s["refused"] and q["kind"] != "unanswerable"
    row[3] += s["unit_error"]

print(f"{'kind':14}{'n':>5}{'correct':>9}{'95% range':>14}{'wrongly refused':>17}{'unit errors':>13}")
total = [0, 0, 0, 0]
for kind in ("lookup", "change", "ratio", "unanswerable"):
    n, c, r, u = by_kind[kind]
    lo, hi = wilson(c, n)
    print(f"{kind:14}{n:5}{c / n:9.1%}{f'{lo:.0%}-{hi:.0%}':>14}{r:17}{u:13}")
    total = [a + b for a, b in zip(total, (n, c, r, u))]
n, c, r, u = total
lo, hi = wilson(c, n)
print(f"{'all':14}{n:5}{c / n:9.1%}{f'{lo:.0%}-{hi:.0%}':>14}{r:17}{u:13}")
print(f"\n{c} of {n} correct.")
