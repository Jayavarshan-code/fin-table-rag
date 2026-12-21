# fin-table-rag

Numeric questions about SEC filings, answered with the exact figure and the row it came from, using only local models
(qwen3:8b and nomic-embed-text through Ollama on a free Colab GPU, no paid API).

Plain RAG fails on financial tables: it loses "in millions" and answers 132,175 for $132,175,000,000, picks the wrong
year's column, does the subtraction wrong, and never finds the right table. Modern 10-Ks tag every number in their
statements (inline XBRL), so code can read each figure exactly. The model only plans the question and picks which
reported line item is meant; code finds the candidates, reads the dollars, computes changes and margins, and a verifier
re-reads every cited fact before an answer is allowed out.

```
python -m fin_table_rag.demo "How did Apple's net income change in its latest fiscal year?"
python -m fin_table_rag.demo --compare "What was Microsoft's revenue in its latest fiscal year?"
```

```
TABLE-AWARE
  Apple Inc.: net income was $132.18 billion for the period ended 2026-09-26, versus $112.01 billion at 2025-09-27 (+18.00%).
  evidence: us-gaap:NetIncomeLoss = 132,175 (scale 10^6), period ended 2026-09-26
            row "Net income" in table "CONSOLIDATED STATEMENTS OF OPERATIONS", filing 0000320193-26-000026
  verifier: passed (cited facts re-read from the store, numbers recomputed)
```

## Results

The first table: 12 companies (24 filings), same model, temperature 0. Correct = within the rounding the filing itself prints
(change questions also need the percent within 0.1 point; margins within 0.1 point). 95% Wilson ranges in brackets.

| | Plain text-chunk RAG | Table-aware |
|---|---|---|
| **215 generated questions** | | |
| lookup (92) | 1% | 99% (94-100) |
| change (92) | 1% | 99% (94-100) |
| margin (11) | 9% | 91% (62-98) |
| unanswerable, correctly refused (20) | 90% | 100% (84-100) |
| right digits, wrong unit | 57 answers | 0 |
| answerable questions wrongly refused | 83 | 0 |
| median seconds per answer | 6.6 | 2.6 |
| **35 hand-worded questions** | 17% (6/35) | 94% (33/35) |

Plain RAG's unit errors are not the whole story: even if every wrong-unit answer were counted right, it would reach only
about 30% on lookups and changes, because it also refuses 43% of answerable questions (the right table is often not in
the six retrieved chunks) and picks wrong periods.

**These numbers are tuned, not a clean test.** After the first full run (97%, 208/215) I read the misses and added one
rule: "net income" and "equity" mean the parent company's figure unless the question mentions minority interests
(`PARENT_ONLY` in `tablerag.py`). Before that, the model chose the minority-inclusive figure for Duke, Pfizer and
Prologis. Earlier prompt changes (reading "last fiscal year" as the latest year, ignoring the planner's own "future" flag
because it calls any date past its training "future") were also made after seeing misses on the 35 hand-worded
questions. The generated questions share one wording template. A fresh set of questions from someone else is the real test.

### Held-out test: 48 more companies

The prompts, rules and candidate ranker were tuned on the first 12 companies. I then added 48 companies from filings already
downloaded (96 filings, 811 generated questions) and ran the system without tuning on them. Result: **94.6% correct
(767/811; 95% range 93-96)**, with 0 unit errors and all 82 unanswerable questions refused. By kind: lookup 97%, change 92%,
margin 87%. Where code picks the line item from an exact row label it is right 98% of the time (500/510); where the model
chooses it is right 89% (225/253).

The 44 misses: 6 restated prior-year values (the system uses the newest filing's figure, the answer key an older one), 16
cases where two legitimate figures exist and the system took the other (revenue definitions at Bank of America, American
Express, Chevron; net income variants at AMD, Oracle, Tesla), 16 clearly wrong line items (equity answered with total
liabilities, cash balance answered with the change in cash, current assets for total assets), and 6 wrong refusals.
Two bugs found only at this scale were fixed along the way: company matching used the first word of a name, so "American
Tower" and "American Express" were both refused; and a figure that lacked a word of the requested item ("gross profit")
could still be chosen. The held-out numbers above are from after those two fixes. Further tuning on these 48 would make
them a tuned set too; a clean number needs a third batch of companies.

### After the fixes, and a clean third batch

The 16 wrong line items and 16 two-figure cases above led to these changes: candidates are ranked by whether the figure sits in
a primary statement and by balance-versus-flow kind (a balance question never gets a "change in" item); parent-only figures
are preferred over "including noncontrolling interest" variants; impossible answers (equity above assets, net income above
revenue) are refused; the model's choice is asked twice with the options in opposite order, and refused when the two picks
disagree (unless both resolve to the same figure); and the answer mentions other exact-label figures that differ. I also
corrected the answer key to use the newest filing's value for restated periods.

- **Tuned sets, rerun:** the 48-company set 94.6% -> about 98% (wrong answers about 38 -> about 6, wrong refusals 9); the first 12
  companies 98%; the 35 hand-worded questions 91%. These are tuned sets, so they show the fixes work, not how it generalizes.
- **Clean test, 45 more companies never used for tuning (792 questions): 785 correct, 99.1% (95% range 98-100)**, 0 unit
  errors, 0 wrong refusals, all 77 unanswerable questions refused. All 7 misses are wrong line items (BlackRock revenue 3,
  GM 2, Booking equity 1, Thermo Fisher margin 1). Median 2.2 seconds per answer.
- The consistency check is a trade: it removes confident wrong answers, and at its strictest it raised wrong refusals from
  6 to 27 on the 48-company set; comparing picks after the parent-only rule brought that back to 9.

`python -m fin_table_rag.analysis export` writes every question with its exact answer, the system's answer and the cited
row to `data/table_aware_review.csv`.

### What is still wrong

- **Duke revenue (3 of the 215):** the system cites "Total operating revenues", $32.2B, which an analyst would call
  revenue; the answer key uses a narrower tag, $31.7B. I think the key is the arguable side and left it unchanged.
- **Walmart "total sales":** net sales ($706.4B) or total revenues including membership income ($713.2B). Ambiguous wording.
- **"Duke's revenue from selling electric vehicles":** answered with total revenue ($32.2B) instead of refusing. The
  planner dropped the qualifier, and the figure it found really is a revenue line, so the verifier cannot object.
  This is the characteristic failure: right figure, wrong question.
- The verifier checks that an answer matches the facts it cites; it cannot tell that the cited line item is the wrong one.

## How it works

```
question -> plan (model) -> company and dates (code) -> candidate line items (code) -> choice (model or code)
         -> exact dollars, change, margin (code) -> verifier (code) -> answer with the cited row, or a refusal
```

1. **Plan** (`tablerag.py`): the model returns the kind (lookup, change, margin), the line items in standard words, and
   whether the period is the latest, the prior one or explicit. Wording rules in code override it where the question's own
   words settle the matter (a date or fiscal year named, "last fiscal year", "will be").
2. **Company and dates** are found by code, so an unknown company (Tesla) is refused and a date with no figure is refused.
3. **Candidates:** every company-wide dollar figure of the company, ranked by how well the XBRL concept name and the
   table row labels cover the line item (with a few synonyms: income/profit, revenue/sales). The right figure is among
   the top 12 for 92 of 92 company and line-item pairs (tuned against the same figures).
4. **Choice:** if exactly one candidate has a row label that is exactly the requested item, code takes it; otherwise the
   model chooses a numbered option or says none. Then `PARENT_ONLY` applies.
5. **Compute:** values come from the fact store in dollars (scale and sign already applied); change and margin are
   computed in code, so the arithmetic and unit errors of text RAG cannot occur.
6. **Verify:** the cited facts are re-read from the store (exists, company-wide, dollars, right period, same value) and the
   numbers recomputed. Anything that fails becomes a refusal.

## Evaluation tooling

```
python -m fin_table_rag.analysis errors      # sorts every miss by cause (wrong line item, wrong period, refused, ...)
python -m fin_table_rag.analysis verifier    # corrupts correct answers four ways; the verifier rejected 728 of 728 corruptions
python -m fin_table_rag.tablerag recall      # no model: is the right figure among the candidates?
```

The verifier test uses 182 correct answers and four corruptions each (unit slip, 1% error, wrong period cited, fact that
does not exist). It also accepted all 182 untouched answers.

## Pipeline and files

```
python -m fin_table_rag.fetch --raw data/raw_x --tickers T1 T2   # download the newest two 10-Ks per ticker (SEC User-Agent from env)
python -m fin_table_rag.build          # parse the downloaded filings into data/facts.db (SQLite), or Postgres if FIN_DATABASE_URL is set
python -m fin_table_rag.migrate        # copy the SQLite fact files and embedding cache into Postgres (repeatable, nothing re-embedded)
python -m fin_table_rag.questions      # generate data/questions.json from the tags (exact gold answers)
python -m fin_table_rag.baseline run   # the plain RAG baseline (needs Ollama: colab/ollama_server.ipynb on a Colab GPU)
python -m fin_table_rag.tablerag run   # the table-aware system
python -m pytest -q                    # 50 tests, no model needed (the 2 Postgres tests skip unless FIN_DATABASE_URL is set)
```

- `ixbrl.py` reads the tags; `store.py` keeps one row per number and one per distinct figure (`unique_facts`).
- `questions.py` (215 generated) and `handset.py` (35 hand-worded) make the questions; `score.py` scores against exact values.
- `text.py`, `baseline.py`: the plain text-chunk RAG (2,400-character chunks, top 6 by cosine similarity).
- **Postgres is the main store** when `FIN_DATABASE_URL` is set (in `.env`; the command-line tools read it): filings, facts,
  unique facts, the embedding cache (`vector(768)`) and the chunk index live in one pgvector database. `db.py` gives psycopg
  sqlite3's calling style so queries are written once; with the variable unset everything falls back to the SQLite files in
  `data/`. Migration of 105 companies (210 filings, 519,581 facts, 20,634 vectors) took 2 minutes; the candidate figures
  for all 105 companies are identical to SQLite's, and 80 sampled questions gave identical answers on both stores.
- `pgstore.py`: pgvector copy of the baseline's chunk index (HNSW); its top 6 matched exact search on 100 of 100 questions.
- Set `OLLAMA_BASE_URL` to the Colab tunnel. Raw filings are read, never changed, from `FIN_RAW_DIR`.

## Known limits

- Only tagged numbers are covered. Tables in the discussion section (MD&A) usually have no tags.
- 105 companies (60 + 45 added later), two filings each (so changes cover one year); only Prologis and Netflix print in thousands. Wells Fargo has no
  parsed facts (its statements are in an exhibit).
- Company-wide dollar figures only: no per-share values, no segment or breakdown questions yet.
- Questions are one figure, one change or one margin. No multi-company comparisons or free-text "why".
- Scoring tolerance is half a unit of the filing's printed scale, which is too loose for per-share values.
- The Colab tunnel drops when the free session ends; every run script resumes where it stopped.
