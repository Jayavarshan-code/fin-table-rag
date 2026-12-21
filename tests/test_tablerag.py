import json

import pytest

from fin_table_rag import store, tablerag
from fin_table_rag.ixbrl import Fact, Period
from fin_table_rag.tablerag import Facts

FY25, FY24 = ("2024-10-01", "2025-09-30"), ("2023-10-01", "2024-09-30")


def fact(concept, value, period, *, label="row", dims=(), unit="iso4217:USD", eid=None):
    start, end = period if isinstance(period, tuple) else (None, period)
    return Fact(eid or f"{concept}{end}{value}", concept, value, str(value), 6, None, unit,
                Period("duration" if start else "instant", start, end), dims, 0, label, "Statements")


FACTS = [
    fact("us-gaap:Revenues", 1000e6, FY25, label="Total net sales"), fact("us-gaap:Revenues", 800e6, FY24, label="Total net sales"),
    fact("us-gaap:ProfitLoss", 100e6, FY25, label="Net income"), fact("us-gaap:ProfitLoss", 60e6, FY24, label="Net income"),
    fact("us-gaap:IncomeTaxesPaidNet", 9e6, FY25, label="Income taxes paid, net"),
    fact("us-gaap:Assets", 5000e6, "2025-09-30", label="Total assets"),
    fact("us-gaap:Revenues", 300e6, FY25, label="Europe", dims=(("a:Axis", "m:Europe"),)),
    fact("us-gaap:Revenues", 250e6, ("2024-10-01", "2025-03-31"), label="Six months"),
]


@pytest.fixture
def facts(tmp_path):
    conn = store.connect(tmp_path / "t.db")
    store.add_filing(conn, accession="0000000001-25-000001", cik="1", ticker="ALP", company="ALPHA CORP", source="x", facts=FACTS)
    return Facts(conn)


class Scripted:
    """Stands in for the model: a fixed plan, and a choice by concept name."""
    def __init__(self, plan, pick):
        picks = [pick] if isinstance(pick, str) else list(pick)
        self.plan, self.picks, self.calls = plan, [p for p in picks for _ in (0, 1)], 0     # each pick is asked twice (consistency check)

    def complete(self, system, user):
        self.calls += 1
        if system == tablerag.PLAN_SYSTEM:
            return json.dumps(self.plan)
        pick = self.picks.pop(0) if len(self.picks) > 1 else self.picks[0]
        for line in user.splitlines():
            if line[:2].rstrip(".").isdigit() and pick in line:
                return json.dumps({"choice": int(line.split(".")[0])})
        return json.dumps({"choice": None})


def ask(facts, question, plan, pick):
    return tablerag.answer(question, facts, Scripted(plan, pick))


def test_the_company_is_found_by_name_or_ticker_and_unknown_ones_are_not(facts):
    assert tablerag.resolve_company(facts, "What was Alpha's revenue?")[0] == "ALP"
    assert tablerag.resolve_company(facts, "ALP revenue?")[0] == "ALP"
    assert tablerag.resolve_company(facts, "What was Tesla's revenue?") is None


def test_dates_in_a_question_are_read_by_code():
    assert tablerag.dates_in("between September 27, 2025 and September 26, 2026?") == ["2025-09-27", "2026-09-26"]


def test_only_company_wide_annual_figures_are_candidates(facts):
    c = facts.concepts("ALP")["us-gaap:Revenues"]
    assert set(c.series) == {"2025-09-30", "2024-09-30"} and c.series["2025-09-30"][0] == 1000e6


def test_ranking_finds_revenue_by_its_row_label_and_net_income_by_a_synonym(facts):
    cs = facts.concepts("ALP")
    assert tablerag.rank_concepts(cs, "revenue")[0].name == "us-gaap:Revenues"
    assert tablerag.rank_concepts(cs, "net income")[0].name == "us-gaap:ProfitLoss"      # ProfitLoss: profit is a synonym of income
    assert tablerag.rank_concepts(cs, "total assets")[0].name == "us-gaap:Assets"


def test_lookup_gives_dollars_exactly_and_cites_the_fact(facts):
    reply, trace = ask(facts, "What was Alpha's revenue in its latest fiscal year?",
                       {"kind": "lookup", "items": ["revenue"], "period": "latest"}, "Revenues")
    assert reply["value_usd"] == 1000e6 and trace["verified"] and reply["evidence"][0]["row_label"] == "Total net sales"
    assert "$1.00 billion" in reply["quote"]


def test_change_is_computed_by_code_and_the_prior_year_lookup_uses_the_earlier_value(facts):
    reply, _ = ask(facts, "How did Alpha's net income change?", {"kind": "change", "items": ["net income"], "period": "latest"}, "ProfitLoss")
    assert (reply["value_usd"], reply["previous_value_usd"]) == (100e6, 60e6) and reply["percent_change"] == pytest.approx(66.6667, abs=1e-3)
    prior, _ = ask(facts, "What was Alpha's net income the year before that?",
                   {"kind": "lookup", "items": ["net income"], "period": "prior"}, "ProfitLoss")
    assert prior["value_usd"] == 60e6


def test_ratio_divides_the_two_chosen_figures(facts):
    reply, _ = ask(facts, "Alpha's net margin?", {"kind": "ratio", "items": ["net income", "revenue"], "period": "latest"}, ["ProfitLoss", "Revenues"])
    assert reply["ratio"] == pytest.approx(0.1) and len(reply["evidence"]) == 2


def test_refuses_unknown_company_missing_period_future_and_no_matching_line_item(facts):
    plan = {"kind": "lookup", "items": ["revenue"], "period": "latest"}
    assert ask(facts, "What was Tesla's revenue?", plan, "Revenues")[0]["answerable"] is False
    assert ask(facts, "Alpha's revenue for the fiscal year ended September 30, 2031?", plan, "Revenues")[1]["refusal"].startswith("no figure for 2031")
    assert ask(facts, "What was Alpha's revenue in fiscal 1998?", {**plan, "period": "explicit", "fiscal_year": 1998}, "Revenues")[0]["answerable"] is False
    assert ask(facts, "What will Alpha's revenue be?", {**plan, "future": True}, "Revenues")[1]["refusal"] == "the question asks about the future"
    assert ask(facts, "Alpha's gross profit?", {**plan, "items": ["gross profit"]}, "GrossProfit")[0]["answerable"] is False


def test_the_verifier_catches_a_value_that_is_not_the_cited_fact(facts):
    plan = {"kind": "lookup", "items": ["revenue"]}
    good, _ = ask(facts, "Alpha revenue?", {**plan, "period": "latest"}, "Revenues")
    assert tablerag.verify(facts, "ALP", plan, json.loads(json.dumps(good))) == []
    bad = json.loads(json.dumps(good))
    bad["value_usd"] = 1000.0     # the "in millions" slip
    assert any("does not equal" in p for p in tablerag.verify(facts, "ALP", plan, bad))
    wrong_period = json.loads(json.dumps(good))
    wrong_period["evidence"][0]["period_end"] = "2024-09-30"
    assert any("is for" in p for p in tablerag.verify(facts, "ALP", plan, wrong_period))
    ghost = {"value_usd": 1.0, "evidence": [{"fact": 999999, "period_end": "2025-09-30"}]}
    assert any("does not exist" in p for p in tablerag.verify(facts, "ALP", plan, ghost))


def test_net_income_means_the_parents_figure_unless_minority_interests_are_mentioned(tmp_path):
    both = FACTS + [fact("us-gaap:NetIncomeLoss", 90e6, FY25, label="Net income attributable to Alpha"),
                    fact("us-gaap:NetIncomeLoss", 55e6, FY24, label="Net income attributable to Alpha")]
    conn = store.connect(tmp_path / "b.db")
    store.add_filing(conn, accession="0000000001-25-000001", cik="1", ticker="ALP", company="ALPHA CORP", source="x", facts=both)
    f = Facts(conn)
    plan = {"kind": "lookup", "items": ["net income"], "period": "latest"}
    assert ask(f, "Alpha's net income?", plan, "ProfitLoss")[0]["value_usd"] == 90e6
    assert ask(f, "Alpha's net income including noncontrolling interests?", plan, "ProfitLoss")[0]["value_usd"] == 100e6


def test_two_companies_sharing_a_first_word_are_told_apart(tmp_path):
    conn = store.connect(tmp_path / "c.db")
    for acc, ticker, name in (("A-1", "AMT", "AMERICAN TOWER CORP /MA/"), ("A-2", "AXP", "AMERICAN EXPRESS CO"), ("A-3", "JPM", "JPMORGAN CHASE & CO")):
        store.add_filing(conn, accession=acc, cik="1", ticker=ticker, company=name, source="x", facts=FACTS[:1])
    f = Facts(conn)
    assert tablerag.resolve_company(f, "What was American Tower Corp /Ma/'s revenue?")[0] == "AMT"
    assert tablerag.resolve_company(f, "What was American Express's revenue?")[0] == "AXP"
    assert tablerag.resolve_company(f, "What was JPMorgan's net income?")[0] == "JPM"
    assert tablerag.resolve_company(f, "What was American's revenue?") is None


def test_a_figure_that_lacks_a_word_of_the_line_item_is_not_accepted(facts):
    plan = {"kind": "lookup", "items": ["gross profit"], "period": "latest"}
    assert ask(facts, "Alpha's gross profit?", plan, "ProfitLoss")[1]["refusal"] == "no reported figure is exactly 'gross profit'"
    assert tablerag.grounded(facts.concepts("ALP")["us-gaap:Revenues"], "revenue")


def test_balance_items_are_never_offered_a_flow_and_look_alike_totals_are_dropped(tmp_path):
    more = FACTS + [
        fact("us-gaap:CashAndCashEquivalentsAtCarryingValue", 300e6, "2025-09-30", label="Cash and cash equivalents"),
        fact("us-gaap:CashCashEquivalentsPeriodIncreaseDecrease", 20e6, FY25, label="Net increase in cash"),
        fact("us-gaap:StockholdersEquity", 2000e6, "2025-09-30", label="Total stockholders equity"),
        fact("us-gaap:LiabilitiesAndStockholdersEquity", 5000e6, "2025-09-30", label="Total liabilities and equity")]
    conn = store.connect(tmp_path / "d.db")
    store.add_filing(conn, accession="0000000001-25-000001", cik="1", ticker="ALP", company="ALPHA CORP", source="x", facts=more)
    cs = Facts(conn).concepts("ALP")
    cash = [c.name for c in tablerag.rank_concepts(cs, "cash and cash equivalents")]
    assert "us-gaap:CashCashEquivalentsPeriodIncreaseDecrease" not in cash and cash[0] == "us-gaap:CashAndCashEquivalentsAtCarryingValue"
    equity = [c.name for c in tablerag.rank_concepts(cs, "stockholders equity")]
    assert equity[0] == "us-gaap:StockholdersEquity" and "us-gaap:LiabilitiesAndStockholdersEquity" not in equity


def test_the_sanity_check_refuses_equity_that_equals_total_assets(tmp_path):
    more = FACTS + [fact("us-gaap:LiabilitiesAndStockholdersEquity", 5000e6, "2025-09-30", label="Total equity")]
    conn = store.connect(tmp_path / "e.db")
    store.add_filing(conn, accession="0000000001-25-000001", cik="1", ticker="ALP", company="ALPHA CORP", source="x", facts=more)
    f = Facts(conn)
    reply, trace = ask(f, "Alpha's stockholders equity?", {"kind": "lookup", "items": ["stockholders equity"], "period": "latest"},
                       "LiabilitiesAndStockholdersEquity")
    assert reply["answerable"] is False


class Flip:
    """A model whose pick depends on the order of the options: it always says option 1."""
    def complete(self, system, user):
        return json.dumps({"choice": 1})


def _concept(name, value, label):
    c = tablerag.Concept(name)
    c.series = {"2025-09-30": (value, 1, "A-1", None), "2024-09-30": (value / 2, 2, "A-1", None)}
    c.labels[label] += 1
    return c


def test_picks_that_disagree_by_position_are_accepted_when_they_are_the_same_figure_or_normalise_to_it():
    a = _concept("us-gaap:NetIncomeLoss", 100.0, "Net income")
    b = _concept("us-gaap:ProfitLoss", 100.0, "Net income")           # same numbers: either answer is the same answer
    assert tablerag.choose(Flip(), "q", "net income", [a, b]) is a
    c = _concept("us-gaap:ProfitLoss", 120.0, "Net income including minority")      # a different figure: the position decided
    assert tablerag.choose(Flip(), "q", "net income", [a, c]) is None
    concepts = {"us-gaap:NetIncomeLoss": a, "us-gaap:ProfitLoss": c}
    assert tablerag.choose(Flip(), "q", "net income", [a, c],
                           normalize=lambda x: tablerag.prefer_parent(concepts, x, "q", "net income")) is a
