"""Table-aware answering: the model picks which reported figure answers the question; code does everything exact.

  question --> plan (model: kind, line items, period words)
           --> company and dates resolved by code
           --> candidate concepts for each line item, ranked by code from the XBRL tags and table row labels
           --> choice (model: which numbered candidate is the line item, or none)
           --> values read from the fact store, units already in dollars, change / margin computed by code
           --> verifier re-reads the cited facts and recomputes; anything that does not check out becomes a refusal

The model never reads a number and never does arithmetic, so the unit and arithmetic errors of text RAG cannot happen;
what is left to get wrong is picking the wrong line item, and that is visible in the cited row label.

  python -m fin_table_rag.tablerag run    --questions data/questions.json --out data/tablerag.jsonl   (needs Ollama)
  python -m fin_table_rag.tablerag recall                                                           (no model: is the right line item among the candidates?)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import score as scoring
from .ollama import Chat, OllamaError

TOP_N = 12
STOP = {"the", "of", "and", "for", "in", "a", "an", "from", "by", "at", "its", "to", "total", "on", "as", "with", "or"}
NAME_STOP = {"inc", "corp", "co", "corporation", "company", "group", "the", "ltd", "plc", "holdings", "of", "&"}
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september",
                                     "october", "november", "december"], start=1)}
DATE_RE = re.compile(r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b", re.I)
YEAR_RE = re.compile(r"\b(?:fiscal|FY)\s*(?:year\s*)?(\d{4})\b", re.I)


# ----------------------------------------------------------------------------- text helpers

def _words(text: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return [w for w in re.findall(r"[a-z]+", spaced.lower())]


def tokens(text: str) -> set[str]:
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in _words(text) if w not in STOP}


def dollars(x: float) -> str:
    for size, name in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if abs(x) >= size:
            return f"${x / size:,.2f} {name}"
    return f"${x:,.0f}"


def dates_in(question: str) -> list[str]:
    out = []
    for m in DATE_RE.finditer(question):
        out.append(dt.date(int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2))).isoformat())
    return sorted(set(out))


# ----------------------------------------------------------------------------- the company-wide figures

@dataclass
class Concept:
    name: str
    labels: Counter = field(default_factory=Counter)
    titles: Counter = field(default_factory=Counter)
    series: dict = field(default_factory=dict)   # period end -> (value, fact id, accession, period start)
    occurrences: int = 0
    primary: bool = False    # appears in a table that holds several headline figures together: a primary statement
    kind: str = ""          # instant (a balance at a date) or duration (a flow over a year)


def _is_year(start: str | None, end: str) -> bool:
    return start is not None and 350 <= (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days <= 380


def _accession_key(acc: str) -> tuple:
    parts = acc.split("-")
    return (parts[1], parts[2]) if len(parts) == 3 else (acc,)


HEADLINE = {"us-gaap:Assets", "us-gaap:Liabilities", "us-gaap:LiabilitiesAndStockholdersEquity", "us-gaap:StockholdersEquity",
            "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "us-gaap:Revenues",
            "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax", "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax",
            "us-gaap:NetIncomeLoss", "us-gaap:ProfitLoss", "us-gaap:OperatingIncomeLoss", "us-gaap:GrossProfit",
            "us-gaap:NetCashProvidedByUsedInOperatingActivities", "us-gaap:NetCashProvidedByUsedInInvestingActivities",
            "us-gaap:NetCashProvidedByUsedInFinancingActivities", "us-gaap:CashAndCashEquivalentsAtCarryingValue",
            "us-gaap:IncomeTaxExpenseBenefit", "us-gaap:AssetsCurrent", "us-gaap:LiabilitiesCurrent"}


class Facts:
    """Company-wide dollar figures per ticker: concept -> annual (or point-in-time) values, with the labels they appear under."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.companies = conn.execute("SELECT ticker, MIN(company) FROM filings GROUP BY ticker ORDER BY ticker").fetchall()
        self._cache: dict[str, dict[str, Concept]] = {}

    def concepts(self, ticker: str) -> dict[str, Concept]:
        if ticker in self._cache:
            return self._cache[ticker]
        out: dict[str, Concept] = {}
        rows = self.conn.execute(
            "SELECT u.id, u.accession, u.concept, u.value, u.period_kind, u.period_start, u.period_end, u.occurrences"
            " FROM unique_facts u JOIN filings f USING(accession)"
            " WHERE f.ticker = ? AND u.has_dimensions = 0 AND u.unit = 'iso4217:USD' AND u.period_end IS NOT NULL"
            " ORDER BY u.id", (ticker,)).fetchall()
        for fid, acc, concept, value, kind, start, end, occ in rows:
            if kind == "duration" and not _is_year(start, end):
                continue
            c = out.setdefault(concept, Concept(concept))
            c.kind = kind
            c.occurrences += occ
            old = c.series.get(end)
            if old is None or _accession_key(acc) > _accession_key(old[2]):
                c.series[end] = (value, fid, acc, start)
        for concept, label, title, n in self.conn.execute(
                "SELECT f.concept, f.row_label, f.table_title, COUNT(*) FROM facts f JOIN filings g USING(accession)"
                " WHERE g.ticker = ? AND f.has_dimensions = 0 AND f.unit = 'iso4217:USD' GROUP BY f.concept, f.row_label, f.table_title",
                (ticker,)):
            c = out.get(concept)
            if c is not None:
                if label:
                    c.labels[label] += n
                if title:
                    c.titles[title] += n
        # a table holding several headline figures together (assets, liabilities, equity, revenue, net income ...) is a primary
        # statement, whatever the title extraction made of its heading
        tables: dict[tuple, set] = defaultdict(set)
        for acc, idx, concept in self.conn.execute(
                "SELECT f.accession, f.table_index, f.concept FROM facts f JOIN filings g USING(accession)"
                " WHERE g.ticker = ? AND f.has_dimensions = 0 AND f.unit = 'iso4217:USD' AND f.table_index IS NOT NULL"
                " GROUP BY f.accession, f.table_index, f.concept", (ticker,)):
            tables[(acc, idx)].add(concept)
        for members in tables.values():
            if len(members & HEADLINE) >= 3:
                for concept in members:
                    if concept in out:
                        out[concept].primary = True
        self._cache[ticker] = out
        return out

    def fact(self, fact_id: int) -> dict | None:
        row = self.conn.execute(
            "SELECT id, accession, concept, value, printed, scale, unit, period_kind, period_start, period_end, has_dimensions,"
            " row_label, table_title FROM facts WHERE id = ?", (fact_id,)).fetchone()
        if not row:
            return None
        keys = ("id", "accession", "concept", "value", "printed", "scale", "unit", "period_kind", "period_start", "period_end",
                "has_dimensions", "row_label", "table_title")
        return dict(zip(keys, row))


def _name_key(name: str | None) -> list[str]:
    """The distinctive words of a company name: 'AMERICAN TOWER CORP /MA/' -> ['american', 'tower']."""
    name = re.sub(r"/[a-z]{2}/", " ", (name or "").lower())            # state-of-incorporation suffixes
    return [w for w in re.sub(r"[^a-z0-9& ]", " ", name).split() if w not in NAME_STOP]


def resolve_company(facts: Facts, question: str) -> tuple[str, str] | None:
    """The one company the question names: by ticker, by all the distinctive words of its name, or by the first word when no
    other company shares it ('Apple', 'JPMorgan'; but 'American' alone is not enough to tell Tower from Express)."""
    low = re.sub(r"[^a-z0-9& ]", " ", question.lower().replace("'s", " ").replace("’s", " "))
    words = set(low.split())
    first_words = Counter(_name_key(n)[0] for _, n in facts.companies if _name_key(n))
    hits = []   # (how many of the name's words the question has, ticker, name)
    for ticker, name in facts.companies:
        key = _name_key(name)
        by_ticker = len(ticker) > 1 and re.search(rf"\b{re.escape(ticker)}\b", question)
        by_name = key and (set(key) <= words or (first_words[key[0]] == 1 and key[0] in words))
        if by_ticker or by_name:
            hits.append((len(set(key) & words) + (10 if by_ticker else 0), ticker, name))
    hits.sort(reverse=True)
    # 'Honeywell International Inc' also contains the first word of International Business Machines: the fuller match wins
    return (hits[0][1], hits[0][2]) if hits and (len(hits) == 1 or hits[0][0] > hits[1][0]) else None


# ----------------------------------------------------------------------------- candidates

SYNONYMS = {"income": {"profit", "earning"}, "profit": {"income", "earning"}, "revenue": {"sale"}, "sale": {"revenue"},
            "earning": {"income", "profit"}}


LIGHT = {"net": 0.3, "loss": 0.3}   # in half the names ("NetIncomeLoss", "IncomeTaxesPaidNet"): they hardly decide what an item is


def _covered(q: set[str], t: set[str]) -> float:
    """Share of the line item's words (net and loss count little) found in t, counting a synonym (income / profit) as a match."""
    total = sum(LIGHT.get(w, 1.0) for w in q)
    return sum(LIGHT.get(w, 1.0) for w in q if w in t or SYNONYMS.get(w, set()) & t) / total


def _extra(q: set[str], t: set[str]) -> float:
    """Words t has that the line item does not, a little each (so 'income' prefers 'Income' over 'IncomeTaxExpense...')."""
    own = q | {s for w in q for s in SYNONYMS.get(w, ())}
    return sum(LIGHT.get(w, 1.0) for w in t - own)


PRIMARY_RE = re.compile(r"statements? of (operations|income|earnings|comprehensive income|cash flows|financial (position|condition)|"
                        r"consolidated)|balance sheets?|income statements?", re.I)
BALANCE_WORDS = ("asset", "liabilit", "equity", "stockholder", "shareholder", "shareowner", "equivalent", "inventor", "receivable")
FLOW_WORDS = ("revenue", "sale", "income", "profit", "earning", "expense", "provided", "activit", "cost")
ALWAYS_FORBID = ("increase", "decrease", "change", "disclosure", "fair", "percentage", "adjustment", "deferred")
FAMILY_FORBID = {                     # words in a concept's NAME that say it is a different figure than the family asked for
    "equity": ("liabilit",), "assets": ("current", "noncurrent", "liabilit"), "liabilities": ("equity", "current", "noncurrent"),
    "net income": ("before", "continuing", "common", "basic", "diluted", "available", "comprehensive"),
    "revenue": ("cost", "remaining", "unearned", "growth"),
}


def _has(words: set[str], prefix: str) -> bool:
    return any(w.startswith(prefix) for w in words)


def item_kind(phrase: str) -> str | None:
    """'instant' for a balance-sheet item (assets, equity, cash balance), 'duration' for a flow (income, revenue, cash from operations)."""
    q = tokens(phrase)
    if any(_has(q, w) for w in FLOW_WORDS):
        return "duration"
    return "instant" if any(_has(q, w) for w in BALANCE_WORDS) else None


def item_family(phrase: str) -> str | None:
    q = tokens(phrase)
    if _has(q, "equity") or _has(q, "stockholder") or _has(q, "shareholder"):
        return "equity"
    if _has(q, "asset") and not _has(q, "current"):
        return "assets"
    if _has(q, "liabilit") and not _has(q, "current"):
        return "liabilities"
    if "income" in q and "net" in q and not _has(q, "operating"):
        return "net income"
    if _has(q, "revenue") or "sale" in q:
        return "revenue"
    return None


def forbidden(c: Concept, phrase: str) -> bool:
    """True if the concept's name says it is something else than what was asked (a change in cash for a cash balance,
    liabilities-and-equity for equity, current assets for total assets)."""
    q, name = tokens(phrase), tokens(c.name.split(":")[-1])
    words = ALWAYS_FORBID + FAMILY_FORBID.get(item_family(phrase) or "", ())
    return any(_has(name, w) and not _has(q, w) for w in words)


def primary_share(c: Concept) -> bool:
    return c.primary


def rank_concepts(concepts: dict[str, Concept], phrase: str, n: int = TOP_N) -> list[Concept]:
    """The concepts whose name and row labels best cover the line item's words; headline figures print in many tables,
    in the primary statements. Balances are never offered for a flow and the other way round, and a concept whose name
    says it is a different figure is dropped (unless nothing else is left)."""
    q = tokens(phrase)
    if not q:
        return []
    scored = []
    for c in concepts.values():
        name_t = tokens(c.name.split(":")[-1])
        label_ts = [(tokens(label), cnt) for label, cnt in c.labels.most_common(6)]
        cover = _covered(q, name_t)
        best_label = 0.0
        for lt, cnt in label_ts:
            if lt:
                best_label = max(best_label, _covered(q, lt) - 0.04 * _extra(q, lt))
        s = max(cover - 0.06 * _extra(q, name_t), best_label)
        if cover == 0 and best_label <= 0:
            continue
        scored.append((s + 0.03 * math.log1p(c.occurrences) + (0.25 if primary_share(c) else 0.0), c))
    scored.sort(key=lambda t: -t[0])
    ranked = [c for _, c in scored]
    wanted = item_kind(phrase)
    for keep in (lambda c: (wanted is None or c.kind == wanted) and not forbidden(c, phrase),
                 lambda c: wanted is None or c.kind == wanted):          # soft: fall back if the strict filter empties the list
        kept = [c for c in ranked if keep(c)]
        if kept:
            return kept[:n]
    return ranked[:n]


def exact_label_matches(cands: list[Concept], phrase: str) -> list[Concept]:
    """Candidates with a row label that is exactly the requested line item (ignoring total, net and synonyms)."""
    q = tokens(phrase) - set(LIGHT)
    if not q:
        return []
    out = []
    for c in cands:
        for label in c.labels:
            lt = tokens(label) - set(LIGHT)
            if lt and _covered(q, lt) == 1.0 and not _extra(q, lt):
                out.append(c)
                break
    return out


# "Net income" and "equity" mean the parent company's figure unless the question says otherwise; each of these concepts is the
# version that includes minority (noncontrolling) interests, and the value is its parent-only sibling.
PARENT_ONLY = {
    "us-gaap:ProfitLoss": "us-gaap:NetIncomeLoss",
    "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": "us-gaap:StockholdersEquity",
}
MINORITY_RE = re.compile(r"noncontrolling|non-controlling|minority|consolidated and affiliated|including", re.I)


VARIANT_RE = re.compile(r"IncludingPortionAttributableTo|IncludingNoncontrolling|AvailableToCommon|ContinuingOperations$|"
                        r"IncludingPreferred", re.I)
PARENT_BY_FAMILY = {"net income": "us-gaap:NetIncomeLoss", "equity": "us-gaap:StockholdersEquity"}


def prefer_parent(concepts: dict[str, Concept], pick: Concept, question: str, phrase: str = "") -> Concept:
    """The parent company's figure instead of a variant (including minority interests, after preferred dividends, continuing
    operations only), unless the question asks for the variant."""
    if MINORITY_RE.search(question):
        return pick
    sibling = concepts.get(PARENT_ONLY.get(pick.name, ""))
    if sibling is None and VARIANT_RE.search(pick.name.split(":")[-1]):
        sibling = concepts.get(PARENT_BY_FAMILY.get(item_family(phrase) or "", ""))
    return sibling if sibling is not None and sibling.series and sibling is not pick else pick


def grounded(c: Concept, phrase: str) -> bool:
    """Does the chosen figure carry every word of the requested line item (income = profit, revenue = sales) in its name or a
    row label? 'Gross profit' is not grounded in OperatingIncomeLoss, however close the two look."""
    seen = tokens(c.name.split(":")[-1])
    for label in c.labels:
        seen |= tokens(label)
    return all(w in seen or SYNONYMS.get(w, set()) & seen for w in tokens(phrase) - set(LIGHT))


SHOWN = 8       # options the model sees; the candidate list itself can be longer


def describe(i: int, c: Concept) -> str:
    ends = sorted(c.series, reverse=True)
    labels = "; ".join(f'"{l}"' for l, _ in c.labels.most_common(3)) or "(no row label)"
    values = f"{dollars(c.series[ends[0]][0])} at {ends[0]}" + (f", {dollars(c.series[ends[1]][0])} at {ends[1]}" if len(ends) > 1 else "")
    where = "in a primary financial statement" if c.primary else "only in notes or other tables"
    return f"{i}. {c.name} | row labels: {labels} | {where} | {values}"


# ----------------------------------------------------------------------------- the model's two small jobs

PLAN_SYSTEM = (
    "You turn a question about a company's annual report into a plan. Reply with JSON only:\n"
    '{"kind": "lookup" | "change" | "ratio", "items": [line items], "period": "latest" | "prior" | "explicit", '
    '"fiscal_year": number or null, "future": true or false}\n'
    "kind: lookup = one figure; change = how a figure moved versus an earlier year (dollar and percent); "
    "ratio = a margin or share of one figure in another.\n"
    "items: the line item(s) written in standard financial-statement words, for example: revenue, net income, operating income, "
    "gross profit, total assets, total liabilities, cash and cash equivalents, stockholders equity, "
    "net cash provided by operating activities. Never include the company name or the period. For a ratio give two items, "
    "the numerator first (a profit margin is net income then revenue).\n"
    "period: latest = the latest fiscal year or date, 'last fiscal year' / 'last year' (the most recently completed year), or no period named; prior = the year BEFORE the latest "
    "(asked as a single figure, such as 'the year before that'); explicit = a named date or fiscal year (put the year in fiscal_year "
    "if only a year is named). 'Earned from operations' means operating income; 'cash generated by operations' means "
    "net cash provided by operating activities. future: true if the question asks about the future (will be, forecast)."
)

CHOOSE_SYSTEM = (
    "You map a financial line item to the reported figure that holds it. The options are numbered. Choose the option that is "
    "exactly the requested line item for the whole company: not a part of it, a segment, a tax effect, a per-share figure or a "
    "different item with a similar name. Prefer the plain figure over one that says \'including portion attributable to noncontrolling interest\' unless the question mentions noncontrolling or minority interests. If no option is exactly the requested item, choose null. Reply with JSON only: "
    '{"choice": number or null}'
)


def _json(raw: str) -> dict | None:
    try:
        data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    except (ValueError, AttributeError):
        return None
    return data if isinstance(data, dict) else None


def make_plan(chat, question: str) -> dict | None:
    plan = _json(chat.complete(PLAN_SYSTEM, f"Question: {question}"))
    if not plan or plan.get("kind") not in ("lookup", "change", "ratio") or not isinstance(plan.get("items"), list):
        return None
    plan["items"] = [str(i) for i in plan["items"] if i][:2]
    need = 2 if plan["kind"] == "ratio" else 1
    return plan if len(plan["items"]) >= need else None


def _ask(chat, question: str, phrase: str, cands: list[Concept]) -> Concept | None:
    options = "\n".join(describe(i, c) for i, c in enumerate(cands, start=1))
    reply = _json(chat.complete(CHOOSE_SYSTEM, f"Question: {question}\nLine item wanted: {phrase}\n\nOptions:\n{options}"))
    pick = reply.get("choice") if reply else None
    if isinstance(pick, str) and pick.strip().isdigit():
        pick = int(pick)
    return cands[pick - 1] if isinstance(pick, int) and not isinstance(pick, bool) and 1 <= pick <= len(cands) else None


def same_figures(a: Concept, b: Concept) -> bool:
    """Two concepts that report the same numbers for the periods they share (net income vs profit, when there is no minority
    interest): whichever is chosen, the answer is the same."""
    shared = sorted(set(a.series) & set(b.series), reverse=True)[:2]
    return bool(shared) and all(a.series[e][0] == b.series[e][0] for e in shared)


def choose(chat, question: str, phrase: str, cands: list[Concept], *, check: bool = True, normalize=None) -> Concept | None:
    """The model's pick. With check, it is asked again with the options in the opposite order and the pick stands only if both
    orders agree (a model that follows position rather than meaning shows up as a disagreement, and becomes a refusal).
    Picks agree after normalize (the parent-only rule) or when they report the same figures."""
    cands = cands[:SHOWN]
    first = _ask(chat, question, phrase, cands)
    if first is None or not check:
        return first
    second = _ask(chat, question, phrase, cands[::-1])
    if second is None:
        return None
    a, b = (normalize(first), normalize(second)) if normalize else (first, second)
    return a if (a is b or same_figures(a, b)) else None


# ----------------------------------------------------------------------------- periods, values, answer

def _pick_period(series: dict, plan: dict, question: str, *, second: bool = False) -> tuple[str | None, str | None]:
    """The period end(s) the question means, as (end, reason it cannot be answered)."""
    ends = sorted(series, reverse=True)
    explicit = dates_in(question)
    if explicit:
        wanted = explicit[-1] if not second else (explicit[0] if len(explicit) > 1 else None)
        if wanted is None:
            return None, "no earlier date named"
        return (wanted, None) if wanted in series else (None, f"no figure for {wanted}")
    year = plan.get("fiscal_year") or (int(m.group(1)) if (m := YEAR_RE.search(question)) else None)
    if year and plan.get("period") == "explicit":
        match = [e for e in ends if int(e[:4]) == int(year)]
        return (match[0], None) if match else (None, f"no figure for fiscal {year}")
    return (ends[0], None) if ends else (None, "no data")


def build_reply(facts: Facts, ticker: str, plan: dict, question: str, chosen: list[Concept]) -> tuple[dict, str | None]:
    """(reply, refusal reason). Values come straight from the store, in dollars; change and ratio are computed here."""
    kind = plan["kind"]
    if kind == "ratio":
        a, b = chosen
        common = sorted(set(a.series) & set(b.series), reverse=True)
        explicit = dates_in(question)
        end = explicit[-1] if explicit else (common[0] if common else None)
        if end is None or end not in a.series or end not in b.series:
            return {}, "the two figures share no period"
        (va, fa, *_), (vb, fb, *_) = a.series[end], b.series[end]
        if vb == 0:
            return {}, "denominator is zero"
        return {"answerable": True, "value_usd": None, "ratio": va / vb,
                "evidence": [{"fact": fa, "period_end": end}, {"fact": fb, "period_end": end}]}, None

    c = chosen[0]
    end, why = _pick_period(c.series, plan, question)
    if end is None:
        return {}, why
    ends = sorted(c.series, reverse=True)
    if kind == "lookup" and plan.get("period") == "prior" and not dates_in(question) and not plan.get("fiscal_year"):
        if len(ends) < 2:
            return {}, "no earlier period in the filings"
        end = ends[1]
    value, fact_id, *_ = c.series[end]
    reply = {"answerable": True, "value_usd": value, "evidence": [{"fact": fact_id, "period_end": end}]}
    if kind == "change":
        prev_end, why = _pick_period(c.series, plan, question, second=True) if len(dates_in(question)) > 1 else (None, None)
        if prev_end is None:
            earlier = [e for e in ends if e < end]
            if not earlier:
                return {}, "no earlier period in the filings"
            prev_end = earlier[0]
        pv, pfact, *_ = c.series[prev_end]
        reply["previous_value_usd"] = pv
        reply["percent_change"] = None if pv == 0 else 100.0 * (value - pv) / abs(pv)
        reply["evidence"].append({"fact": pfact, "period_end": prev_end})
    return reply, None


def verify(facts: Facts, ticker: str, plan: dict, reply: dict) -> list[str]:
    """Re-read every cited fact and recompute the numbers from them; the list of problems (empty = verified)."""
    problems, values = [], []
    for ev in reply.get("evidence", []):
        f = facts.fact(ev["fact"])
        if f is None:
            problems.append(f"fact {ev['fact']} does not exist")
            continue
        if f["has_dimensions"] or f["unit"] != "iso4217:USD":
            problems.append(f"fact {f['id']} is not a company-wide dollar figure")
        if f["period_end"] != ev["period_end"]:
            problems.append(f"fact {f['id']} is for {f['period_end']}, not {ev['period_end']}")
        values.append(f["value"])
        ev.update(concept=f["concept"], printed=f["printed"], scale=f["scale"], row_label=f["row_label"],
                  table_title=f["table_title"], accession=f["accession"])
    if problems or not values:
        return problems or ["no cited fact"]
    kind = plan["kind"]
    if kind == "ratio" and abs(reply["ratio"] - values[0] / values[1]) > 1e-12:
        problems.append("ratio does not equal the cited numerator over the cited denominator")
    if kind != "ratio" and values[0] != reply["value_usd"]:
        problems.append("value does not equal the cited fact")
    if kind == "change" and (len(values) != 2 or values[1] != reply["previous_value_usd"]):
        problems.append("previous value does not equal the cited fact")
    return problems


def sanity(concepts: dict[str, Concept], plan: dict, chosen: list[Concept], reply: dict) -> str | None:
    """Accounting identities that need no answer key: a wrong line item usually breaks one of them."""
    if plan["kind"] == "ratio" or not reply.get("evidence"):
        return None
    end, value = reply["evidence"][0]["period_end"], reply["value_usd"]

    def at(name: str):
        c = concepts.get(name)
        return c.series[end][0] if c is not None and end in c.series else None

    family, assets, equity = item_family(plan["items"][0]), at("us-gaap:Assets"), at("us-gaap:StockholdersEquity")
    revenue = at("us-gaap:Revenues") or at("us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax")
    if family == "equity" and assets is not None and value >= assets:
        return "equity is not below total assets"
    if family == "assets" and ((equity is not None and value < equity) or (at("us-gaap:CashAndCashEquivalentsAtCarryingValue") or 0) > value):
        return "total assets are below equity or cash"
    if item_kind(plan["items"][0]) == "instant" and "cash" in tokens(plan["items"][0]) and assets is not None and value > assets:
        return "cash is above total assets"
    if family == "net income" and revenue is not None and revenue > 0 and value > revenue:
        return "net income is above revenue"
    return None


def when(plan: dict) -> str:
    """A balance-sheet figure is 'as of' a date; a flow (income, cash flow) covers 'the period ended' a date."""
    return "as of" if item_kind(plan["items"][0]) == "instant" else "for the period ended"


def sentence(plan: dict, reply: dict, company: str) -> str:
    ev = reply["evidence"]
    if plan["kind"] == "ratio":
        return f"{company}: {plan['items'][0]} / {plan['items'][1]} = {reply['ratio']:.4f} for the period ended {ev[0]['period_end']}."
    w = when(plan)
    s = f"{company}: {plan['items'][0]} was {dollars(reply['value_usd'])} {w} {ev[0]['period_end']}"
    if plan["kind"] == "change":
        s += f", versus {dollars(reply['previous_value_usd'])} {w} {ev[1]['period_end']} ({reply['percent_change']:+.2f}%)"
    s += "."
    if reply.get("alternatives"):
        s += " Another figure is reported under the same name: " + "; ".join(
            f"{a['concept'].split(':')[-1]} {dollars(a['value_usd'])}" for a in reply["alternatives"]) + "."
    return s


FUTURE_RE = re.compile(r"\b(will|would|forecast|projected?|expected to be|going to)\b", re.I)
LAST_YEAR_RE = re.compile(r"\b(last|most recent|latest) (fiscal )?year\b", re.I)
BEFORE_RE = re.compile(r"\b(before|prior|previous|earlier|preceding)\b", re.I)


def apply_wording(plan: dict, question: str) -> dict:
    """Rules the question's own words settle, so the planner cannot get them wrong."""
    plan = dict(plan)
    plan["future"] = bool(FUTURE_RE.search(question))      # the model's own flag is not trusted: it calls any date past its training "future"
    if YEAR_RE.search(question) and not dates_in(question):
        plan["period"], plan["fiscal_year"] = "explicit", int(YEAR_RE.search(question).group(1))     # a named year is never "latest"
    elif LAST_YEAR_RE.search(question) and not BEFORE_RE.search(question):
        plan["period"] = "latest"                                                                      # "last fiscal year" = the latest one
    return plan


def refuse(reason: str, trace: dict) -> tuple[dict, dict]:
    trace["refusal"] = reason
    return {"answerable": False, "value_usd": None, "quote": reason}, trace


def answer(question: str, facts: Facts, chat, *, replay_plan: dict | None = None, check: bool = True) -> tuple[dict, dict]:
    """(reply in the baseline's JSON shape plus evidence, trace of what each step decided). replay_plan reuses a stored plan
    (the plan call is deterministic at temperature 0), so a re-run repeats only the steps that changed."""
    trace: dict = {}
    company = resolve_company(facts, question)
    if company is None:
        return refuse("the question does not name one of the companies in the filings", trace)
    ticker, name = company
    trace["ticker"] = ticker
    plan = replay_plan if replay_plan is not None else make_plan(chat, question)
    trace["plan"] = plan
    if plan is None:
        return refuse("could not understand the question", trace)
    plan = apply_wording(plan, question)
    if plan.get("future"):
        return refuse("the question asks about the future", trace)
    concepts = facts.concepts(ticker)
    chosen, shown = [], []
    for phrase in plan["items"][:2 if plan["kind"] == "ratio" else 1]:
        cands = [c for c in rank_concepts(concepts, phrase) if c.series]
        shown.append([c.name for c in cands])
        exact = exact_label_matches(cands, phrase)
        if len(exact) == 1:                       # one candidate is printed under exactly this name: no judgment needed
            pick = exact[0]
            trace.setdefault("auto_picked", []).append(pick.name)
        else:
            pick = (choose(chat, question, phrase, cands, check=check,
                           normalize=lambda c: prefer_parent(concepts, c, question, phrase)) if cands else None)
            if pick is None and cands:
                trace.setdefault("unsure", []).append(phrase)
        if pick is None:
            trace["candidates"] = shown
            return refuse(f"no reported figure is exactly '{phrase}'", trace)
        if not grounded(pick, phrase):
            trace["candidates"] = shown
            return refuse(f"no reported figure is exactly '{phrase}'", trace)
        better = prefer_parent(concepts, pick, question, phrase)
        if better is not pick:
            trace.setdefault("parent_only", []).append(f"{pick.name} -> {better.name}")
        chosen.append(better)
    trace["candidates"], trace["chosen"] = shown, [c.name for c in chosen]
    reply, why = build_reply(facts, ticker, plan, question, chosen)
    if why:
        return refuse(why, trace)
    broken = sanity(concepts, plan, chosen, reply)
    if broken:
        return refuse("sanity check failed: " + broken, trace)
    problems = verify(facts, ticker, plan, reply)
    if problems:
        return refuse("verification failed: " + "; ".join(problems), trace)
    if plan["kind"] != "ratio":      # another figure printed under the same name, with a different value: say so
        end = reply["evidence"][0]["period_end"]
        others = [(c.name, c.series[end][0]) for c in exact_label_matches(cands, plan["items"][0])
                  if c is not chosen[0] and end in c.series and abs(c.series[end][0] - reply["value_usd"]) > 5e-4 * abs(reply["value_usd"])]
        if others:
            reply["alternatives"] = [{"concept": n, "value_usd": v} for n, v in others[:2]]
    reply["quote"] = sentence(plan, reply, name)
    trace["verified"] = True
    return reply, trace


# ----------------------------------------------------------------------------- run, report, recall

def run(questions: list[dict], facts: Facts, chat, out_path: Path, say=print, *, replay: dict | None = None, check: bool = True) -> None:
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [q for q in questions if q["id"] not in done]
    say(f"{len(done)} already answered, {len(todo)} to go")
    with out_path.open("a", encoding="utf-8") as fh:
        for q in todo:
            started = time.time()
            try:
                reply, trace = answer(q["question"], facts, chat, replay_plan=(replay or {}).get(q["id"]), check=check)
                error = None
            except OllamaError as exc:
                reply, trace, error = None, {}, str(exc)
            result = scoring.score(q, reply) if error is None else {"correct": False, "refused": False, "unit_error": False, "unusable": True}
            fh.write(json.dumps({"id": q["id"], "kind": q["kind"], "scale": q.get("scale"), "reply": reply, "trace": trace, "raw": "",
                                 "error": error, "seconds": round(time.time() - started, 1), **result}, default=str) + "\n")
            fh.flush()
            if error:
                say(f"stopped on {q['id']}: {error}")
                return


def recall(facts: Facts, say=print) -> tuple[int, int]:
    """No model: for each company and standard line item, is the concept that holds the latest value among the top candidates?"""
    from .questions import METRICS, _series
    standard = {"revenue": "revenue", "net_income": "net income", "operating_income": "operating income", "gross_profit": "gross profit",
                "operating_cash_flow": "net cash provided by operating activities", "total_assets": "total assets",
                "total_liabilities": "total liabilities", "equity": "stockholders equity", "cash": "cash and cash equivalents"}
    hit = total = 0
    misses = []
    for ticker, _ in facts.companies:
        concepts = facts.concepts(ticker)
        for metric in METRICS:
            words = standard[metric]
            found = _series(facts.conn, ticker, metric)
            if not found:
                continue
            end = max(found)
            gold = found[end][0]
            total += 1
            cands = [c for c in rank_concepts(concepts, words) if c.series]
            if any(end in c.series and c.series[end][0] == gold for c in cands):
                hit += 1
            else:
                misses.append(f"{ticker} {metric}")
    say(f"the right figure is among the top {TOP_N} candidates for {hit} of {total} company/line-item pairs")
    if misses:
        say("misses: " + ", ".join(misses))
    return hit, total


def main(argv=None) -> int:
    from .baseline import report
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--questions", default="data/questions.json")
    r.add_argument("--db", help="a SQLite file; by default Postgres (FIN_DATABASE_URL) or data/facts.db")
    r.add_argument("--out", default="data/tablerag.jsonl")
    r.add_argument("--limit", type=int)
    r.add_argument("--replay", nargs="*", default=[], help="earlier result files whose stored plans are reused (skips the plan call)")
    r.add_argument("--no-check", action="store_true", help="do not re-ask the model with the options reversed")
    p = sub.add_parser("report")
    p.add_argument("--out", default="data/tablerag.jsonl")
    c = sub.add_parser("recall")
    c.add_argument("--db", help="a SQLite file; by default Postgres (FIN_DATABASE_URL) or data/facts.db")
    args = ap.parse_args(argv)
    if args.cmd == "report":
        print(report(Path(args.out)))
        return 0
    from . import db
    facts = Facts(db.facts_connection(args.db))
    if args.cmd == "recall":
        recall(facts)
        return 0
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    if args.limit:
        questions = questions[:args.limit]
    try:
        replay = {}
        for path in args.replay:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                row = json.loads(line) if line.strip() else None
                if row and (row.get("trace") or {}).get("plan"):
                    replay[row["id"]] = row["trace"]["plan"]
        run(questions, facts, Chat(), Path(args.out), replay=replay, check=not args.no_check)
    except OllamaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(report(Path(args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
