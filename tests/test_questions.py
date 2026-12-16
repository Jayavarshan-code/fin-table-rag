import pytest

from fin_table_rag import questions, store
from fin_table_rag.ixbrl import Fact, Period


def fact(concept, value, end, *, start=None, dims=(), scale=6, unit="iso4217:USD", eid=None):
    kind = "duration" if start else "instant"
    return Fact(eid or f"{concept}{end}{value}", concept, value, str(value), scale, None, unit, Period(kind, start, end), dims, 0, "row", "T")


def build(tmp_path, facts_by_filing, tickers=(("A-1", "AAA", "ALPHA CORP"),)):
    conn = store.connect(tmp_path / "t.db")
    for acc, ticker, company in tickers:
        store.add_filing(conn, accession=acc, cik="1", ticker=ticker, company=company, source="x", facts=facts_by_filing[acc])
    return conn


FY25 = dict(start="2024-10-01", end="2025-09-30")
FY24 = dict(start="2023-10-01", end="2024-09-30")
FACTS = [
    fact("us-gaap:Revenues", 1000e6, FY25["end"], start=FY25["start"]), fact("us-gaap:Revenues", 800e6, FY24["end"], start=FY24["start"]),
    fact("us-gaap:NetIncomeLoss", 100e6, FY25["end"], start=FY25["start"]), fact("us-gaap:NetIncomeLoss", 60e6, FY24["end"], start=FY24["start"]),
    fact("us-gaap:Assets", 5000e6, FY25["end"]),
    fact("us-gaap:Revenues", 300e6, FY25["end"], start=FY25["start"], dims=(("a:Axis", "m:Europe"),), eid="seg"),   # a breakdown: never used
    fact("us-gaap:Revenues", 250e6, "2025-03-31", start="2024-10-01", eid="half"),                                    # half a year: never used
]


def test_lookup_uses_the_company_wide_annual_figure_not_a_breakdown_or_a_part_year(tmp_path):
    qs = {q.id: q for q in questions.generate(build(tmp_path, {"A-1": FACTS}))}
    q = qs["AAA-revenue-2025-09-30-lookup"]
    assert q.gold["value"] == 1000e6 and q.scale == 6
    assert "Alpha Corp" in q.question and "September 30, 2025" in q.question


def test_change_and_ratio_are_computed_by_code_from_the_two_values(tmp_path):
    qs = {q.id: q for q in questions.generate(build(tmp_path, {"A-1": FACTS}))}
    ch = qs["AAA-net_income-2025-09-30-change"].gold
    assert (ch["previous_value"], ch["change"]) == (60e6, 40e6) and ch["percent_change"] == pytest.approx(66.6667, abs=1e-3)
    ratio = qs["AAA-net_margin-2025-09-30-ratio"].gold
    assert ratio["value"] == pytest.approx(0.1) and ratio["as_percent"] == pytest.approx(10.0)


def test_balance_sheet_items_are_asked_as_of_a_date(tmp_path):
    qs = {q.id: q for q in questions.generate(build(tmp_path, {"A-1": FACTS}))}
    assert "as of September 30, 2025" in qs["AAA-total_assets-2025-09-30-lookup"].question
    assert "AAA-total_assets-2025-09-30-change" not in qs      # only one year of assets: nothing to compare


def test_unanswerable_questions_cover_a_future_period_and_a_figure_never_reported(tmp_path):
    qs = {q.id: q for q in questions.generate(build(tmp_path, {"A-1": FACTS}))}
    assert qs["AAA-future-unanswerable"].gold["refuse"] and "2027" in qs["AAA-future-unanswerable"].question
    assert qs["AAA-gross_profit-never"].gold["refuse"]
    reported = FACTS + [fact("us-gaap:GrossProfit", 400e6, FY25["end"], start=FY25["start"])]
    assert "AAA-gross_profit-never" not in {q.id for q in questions.generate(build(tmp_path / "b", {"A-1": reported}))}


def test_the_first_concept_a_company_reports_is_used(tmp_path):
    alt = [fact("us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax", 700e6, FY25["end"], start=FY25["start"])]
    qs = {q.id: q for q in questions.generate(build(tmp_path, {"A-1": alt}))}
    assert qs["AAA-revenue-2025-09-30-lookup"].gold["value"] == 700e6
