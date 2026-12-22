# fin-table-rag

Numeric questions about SEC filings, answered with the exact figure and the row it came from, using only local models
(qwen3:8b and nomic-embed-text through Ollama on a free Colab GPU, no paid API).

**99.1% correct (785 of 792) on questions for 45 companies never used in tuning, with 0 unit errors. Plain text-chunk RAG
scored about 10% on the original 12-company set.** Re-score the clean test yourself from the committed files:
`python results/check.py` (no GPU, no database).

![The table-aware pipeline: the model plans and sometimes chooses, code does everything else](docs/pipeline.png)

Plain RAG fails on financial tables: it loses "in millions" and answers 61,160 for $61,160,000,000, picks the wrong
year's column, does the subtraction wrong, and never finds the right table. Modern 10-Ks tag every number in their
statements (inline XBRL), so code can read each figure exactly. The model only plans the question and picks which
reported line item is meant; code finds the candidates, reads the dollars, computes changes and margins, and a verifier
re-reads every cited fact before an answer is allowed out. When it is not sure, it refuses and says why.

```
python -m fin_table_rag.demo "How did Apple's net income change in its latest fiscal year?"
python -m fin_table_rag.demo --compare "What was Microsoft's revenue in its latest fiscal year?"
```

```
TABLE-AWARE
  Apple Inc.: net income was $132.18 billion for the period ended 2026-09-26, versus $112.01 billion for the period ended 2025-09-27 (+18.00%).
  evidence: us-gaap:NetIncomeLoss = 132,175 (scale 10^6), period ended 2026-09-26
            row "Net income" in table "CONSOLIDATED STATEMENTS OF OPERATIONS", filing 0000320193-26-000026
  verifier: passed (cited facts re-read from the store, numbers recomputed)
```

A design write-up with the architecture, schema and pipeline diagrams is in [docs/fin-table-rag-design.pdf](docs/fin-table-rag-design.pdf).

## Results at a glance

Same model, temperature 0. Correct means within the rounding the filing itself prints (change questions also need the
percent within 0.1 point; margins within 0.1 point). Questions are generated from the tags, so every gold answer is exact.

| Question set | Questions | Plain text-chunk RAG | Table-aware | What the set is |
|---|---|---|---|---|
| Original, 12 companies | 215 | about 10% | 98% | tuned on |
| Hand-worded, 12 companies | 35 | 17% (6/35) | 91% (32/35) | tuned after seeing misses |
| Held-out, 48 companies, first run | 811 | not run yet | 94.6% (767/811) | first unseen test |
| Held-out, 48 companies, after fixes | 811 | not run yet | about 98% | now also tuned on |
| **Clean test, 45 companies** | **792** | not run yet | **99.1% (785/792; 95% range 98-100)** | **never used for tuning** |

Only the last row estimates how the system generalises. On it: lookup 99%, change 99%, ratio 95%, all 77 unanswerable
questions refused, 0 unit errors, 0 answerable questions wrongly refused, median 2.2 seconds per answer.

**Check it yourself.** [`results/clean_test/`](results/clean_test/) holds the 792 questions (each with its exact answer, read from
the filing's own tags) and the system's 792 answers. `python results/check.py` re-scores them with the scoring rules in
`src/fin_table_rag/score.py` and prints the last row above. [`results/review.csv`](results/review.csv) lists the questions of
every set with the exact answer, the system's answer, the verdict, the miss cause and the cited row and table.

The plain-RAG baseline has been run only on the original 12 companies: lookup 1 of 92, change 1 of 92, margin 1 of 11,
18 of 20 unanswerable refused, 57 answers with the right digits and the wrong unit, 83 answerable questions wrongly
refused, median 6.6 seconds. Counting every wrong-unit answer as right would still give about 30% on lookups and changes,
because it also refuses 43% of answerable questions (the right table is often not in the six retrieved chunks) and picks
wrong periods. **The baseline on the 93 newer companies is not finished**, so the head-to-head comparison rests on the first
12 companies. The numbers there are tuned, not clean.

## Quick start

Developed and tested on Python 3.12 (`pyproject.toml` allows 3.11 or newer, but 3.11 is untested). Needs Docker for Postgres and a GPU for the model (a free Colab T4 works).

```
python -m venv .venv && .venv/Scripts/activate            # or source .venv/bin/activate
pip install -e ".[pg,dev]"
python -m pytest -q                                       # 50 tests, no model needed (2 Postgres tests skip without a database)
```

1. **Database (optional but recommended).** Postgres with pgvector is the main store. Without it everything falls back to
   SQLite files in `data/`.
   ```
   docker run -d --name fin-pg -p 5443:5432 -e POSTGRES_PASSWORD=<password> pgvector/pgvector:pg16
   ```
   Create a database, then put `FIN_DATABASE_URL=postgresql://<user>:<password>@localhost:5443/<db>` in `.env`. The
   command-line tools read `.env`; library code and the tests read only the environment, so a test run cannot touch the
   real database by accident.
2. **Model server.** Open `colab/ollama_server.ipynb` on a Colab GPU runtime, run its cells (they start Ollama, pull
   `qwen3:8b` and `nomic-embed-text`, and open a tunnel), then `export OLLAMA_BASE_URL=<the tunnel address>`. Locally, the
   default is `http://localhost:11434`.
3. **Filings.** `data/` is not in the repository. Download and parse filings yourself:
   ```
   python -m fin_table_rag.fetch --raw data/raw --tickers AAPL MSFT      # newest two 10-Ks per ticker
   python -m fin_table_rag.build --raw data/raw --all                    # parse every company in that folder into the store
   python -m fin_table_rag.questions                                     # generate questions with exact gold answers
   ```
   `fetch` needs a contact string for SEC's User-Agent rule: set `SEC_USER_AGENT` in the environment. It is never printed.
4. **Ask and evaluate.**
   ```
   python -m fin_table_rag.demo "What was Microsoft's total assets as of its latest fiscal year end?"
   python -m fin_table_rag.tablerag run --questions data/questions.json --out data/tablerag.jsonl
   python -m fin_table_rag.baseline run --questions data/questions.json --out data/baseline.jsonl
   python -m fin_table_rag.analysis errors --questions data/questions.json --out data/tablerag.jsonl
   ```
   Runs are resumable: a dropped tunnel stops the run and the same command continues where it stopped.

To copy existing SQLite files into Postgres: `python -m fin_table_rag.migrate` (repeatable; nothing is re-parsed or re-embedded).

## How it works

```
question -> plan (model) -> company and dates (code) -> wording rules (code) -> candidate line items (code)
         -> choice (code, or model with an order-reversal check) -> parent-only and sanity checks (code)
         -> exact dollars, change, margin (code) -> verifier (code) -> answer with the cited row, or a refusal
```

1. **Plan** (`tablerag.py`): the model returns the kind (lookup, change, ratio), the line items in standard words, and
   whether the period is the latest, the prior one or explicit. The planner's own "future" flag is ignored; a regular
   expression on the wording decides, together with other wording rules ("last fiscal year", a named year).
2. **Company and dates** are found by code, from the full company name, so an unknown company (Tesla before it was
   loaded) and a date with no figure are refused.
3. **Candidates:** every company-wide dollar figure, ranked by how well the XBRL concept name and the table row labels
   cover the line item, with a bonus for figures in a primary statement, a filter that gives balance items only point-in-time
   values and flow items only annual values, and forbidden words ("increase", "fair", "deferred") for a plain total.
4. **Choice:** if exactly one candidate has a row label identical to the requested item, code takes it (98% right on the
   first held-out set). Otherwise the model picks a numbered option or says none (89%), and is asked a second time with the
   options in reverse order; if the two picks differ, the system refuses.
5. **Parent-only and sanity:** the parent company's figure is preferred over "including noncontrolling interest" variants
   unless the question mentions minority interests. Impossible answers (equity above assets, net income above revenue) are
   refused.
6. **Compute:** values come from the fact store in dollars (scale and sign already applied); change and margin are
   computed in code, so the arithmetic and unit errors of text RAG cannot occur.
7. **Verify:** the cited facts are re-read from the store (exists, company-wide, dollars, right period, same value) and the
   numbers recomputed. Anything that fails becomes a refusal. The reply also mentions other exact-label figures with a
   different value, so ambiguity is shown rather than hidden.

## Data and storage

PostgreSQL with pgvector is the main store when `FIN_DATABASE_URL` is set: `filings` (one row per 10-K), `facts` (every tagged
number with period, unit, scale, dimensions and the table and row label it sits in), `unique_facts` (one row per distinct
figure), `embedding_cache` (every embedding computed, keyed by a hash of model and text) and `fin_chunks` (the baseline's
text chunks with an HNSW cosine index). The same schema runs on SQLite, which the unit tests use.

Current content: 105 companies, 210 filings, 519,581 facts. Two filings per company, so a change question covers one year.
`db.py` gives psycopg sqlite3's calling style so each query is written once. Migration from SQLite was checked: candidate
figures for all 105 companies are identical on both stores, and 80 sampled questions gave identical answers.

## Evaluation and what the failures looked like

- **Three kinds of set.** Tuned (the first 12 companies and the hand-worded questions), tuned after looking (the first 48 held-out
  companies) and clean (the 45 companies above). A set stops being clean the moment anything is tuned on it.
- **Verifier stress test.** 182 correct answers were corrupted four ways (unit slip, 1% error, wrong period cited, fact that does
  not exist); the verifier rejected 728 of 728 corruptions and accepted all 182 untouched answers. It checks that an answer
  matches its cited facts; it cannot tell that the cited line item is the wrong one.
- **Candidate recall:** the right figure was among the top 12 candidates for every question tested (434 of 434, tuned).
- `python -m fin_table_rag.analysis export` writes every question with its exact answer, the system's answer, the verdict,
  the miss cause and the cited row to `data/table_aware_review.csv`.

**First held-out run (48 companies, 94.6%).** The 44 misses were 6 restated prior-year values (answer-key issue), 16 cases
where two legitimate figures exist (revenue definitions at Bank of America, American Express and Chevron; net income variants
at AMD, Oracle and Tesla), 16 clearly wrong line items (equity answered with total liabilities, cash balance answered with
the change in cash) and 6 wrong refusals. That led to the fixes in steps 3 to 7 above and a corrected answer key (newest
filing's value for restated periods). Wrong answers on that set fell from about 38 to about 6.

**The consistency check is a trade-off.** At its strictest it raised wrong refusals on that set from 6 to 27, because the
model's pick sometimes depended on option order even when both picks were the same figure. Comparing picks after the
parent-only rule, or accepting picks that report identical figures, brought it back to 9. In finance a refusal is cheap and
a confident wrong number is expensive, so the check stays on. `--no-check` turns it off for an ablation (not yet run).

**Clean test misses (7 of 792), all wrong line items:** BlackRock revenue (3: the contract-revenue tag instead of net
revenue), General Motors (2), Booking equity (1: total liabilities), Thermo Fisher net margin (1).

## Known limits

- Only tagged, company-wide dollar figures: no per-share values, no segment or breakdown questions, nothing that appears only
  in the discussion section (MD&A tables usually have no tags). Wells Fargo has no parsed facts (its statements are in an exhibit).
- One figure, one change or one margin per question. No multi-company comparisons and no free-text "why".
- The right figure with the wrong question: "revenue from selling electric vehicles" is answered with total revenue because
  the planner drops the qualifier and the verifier sees a real revenue line.
- The generated questions share one wording template; the 91% on hand-worded questions is the more cautious guide to messier
  phrasing. A set of questions written by someone else is the real test.
- Scoring tolerance is half a unit of the filing's printed scale, which is too loose for per-share values.
- The Colab tunnel drops when the free session ends, and some tunnels cut a request at about 100 seconds; every run script
  resumes where it stopped.

## Next steps

Finish the baseline on the 93 newer companies; run the `--no-check` ablation; test a larger chat model on the same
questions; add per-share and segment questions.

## Files

- `ixbrl.py` reads the tags; `store.py` keeps one row per number and one per distinct figure (`unique_facts`); `db.py` chooses
  Postgres or SQLite; `fetch.py` downloads filings; `build.py` parses them; `migrate.py` copies SQLite into Postgres.
- `questions.py` (generated questions with exact gold answers) and `handset.py` (35 hand-worded); `score.py` scores against exact values.
- `text.py`, `baseline.py`, `pgstore.py`: the plain text-chunk RAG (2,400-character chunks, top 6 by cosine similarity) and its pgvector index.
- `ollama.py`: chat and embedding clients with batching, retries and the embedding cache.
- `tablerag.py`: the table-aware system and its command line (`run`, `recall`, `--replay`, `--no-check`).
- `analysis.py` (error causes, verifier test, CSV export) and `demo.py`.
- `tests/`: 50 tests; `colab/ollama_server.ipynb`: the model server notebook; `docs/`: the design write-up.
