# fin-table-rag

Table-aware RAG over SEC filings. Modern 10-Ks tag every number in their statements (inline XBRL), so code can read
each figure exactly: concept, period, unit, scale, sign, breakdown and table. The model will only choose which facts
answer a question and write the sentence; code does the arithmetic and checks every cited fact.

## Status: phase 1 (data and answer key)

```
python -m fin_table_rag.build        # parse the downloaded filings into data/facts.db (SQLite)
python -m fin_table_rag.questions    # generate data/questions.json from the tags
python -m pytest -q
```

- `ixbrl.py` reads the tags; `store.py` keeps one row per number (and one per distinct figure in `unique_facts`).
- `questions.py` builds lookup, change, ratio and unanswerable questions with exact gold answers.
- Raw filings are read, never changed, from `FIN_RAW_DIR` (default: the sec-risk-diff download folder).

## Known limits

- Only tagged numbers are covered. Tables in the discussion section (MD&A) usually have no tags.
- Table titles are the last heading-like line before the table; footnote lines sometimes slip in.
- The 10 first companies all print in millions, so the "in thousands" trap is not yet in the key.
- Generated questions are cleaner than analysts' questions; hand-written ones are still to add.

## Next

Baseline text-chunk RAG and its measurements, then table-aware retrieval, computation and verification.
