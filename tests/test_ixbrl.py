import pytest

from fin_table_rag import store
from fin_table_rag.ixbrl import parse_filing, parse_number

DOC = """<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"
 xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:xbrldi="http://xbrl.org/2006/xbrldi" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<body><div style="display:none"><ix:header><ix:resources>
 <xbrli:context id="d25"><xbrli:entity><xbrli:identifier scheme="x">1</xbrli:identifier></xbrli:entity>
   <xbrli:period><xbrli:startDate>2024-10-01</xbrli:startDate><xbrli:endDate>2025-09-30</xbrli:endDate></xbrli:period></xbrli:context>
 <xbrli:context id="d24"><xbrli:entity><xbrli:identifier scheme="x">1</xbrli:identifier></xbrli:entity>
   <xbrli:period><xbrli:startDate>2023-10-01</xbrli:startDate><xbrli:endDate>2024-09-30</xbrli:endDate></xbrli:period></xbrli:context>
 <xbrli:context id="i25"><xbrli:entity><xbrli:identifier scheme="x">1</xbrli:identifier></xbrli:entity>
   <xbrli:period><xbrli:instant>2025-09-30</xbrli:instant></xbrli:period></xbrli:context>
 <xbrli:context id="seg"><xbrli:entity><xbrli:identifier scheme="x">1</xbrli:identifier>
   <xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">co:EuropeMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity>
   <xbrli:period><xbrli:startDate>2024-10-01</xbrli:startDate><xbrli:endDate>2025-09-30</xbrli:endDate></xbrli:period></xbrli:context>
 <xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
 <xbrli:unit id="eps"><xbrli:divide><xbrli:unitNumerator><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unitNumerator>
   <xbrli:unitDenominator><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unitDenominator></xbrli:divide></xbrli:unit>
</ix:resources></ix:header></div>
<p>CONSOLIDATED STATEMENTS OF OPERATIONS (in millions, except per-share amounts)</p>
<table>
 <tr><td>Net sales</td><td>$<ix:nonFraction id="a" name="us-gaap:Revenues" contextRef="d25" unitRef="usd" scale="6" decimals="-6" format="ixt:num-dot-decimal">1,250</ix:nonFraction></td>
     <td>$<ix:nonFraction id="b" name="us-gaap:Revenues" contextRef="d24" unitRef="usd" scale="6" decimals="-6">1,000</ix:nonFraction></td></tr>
 <tr><td>Europe net sales</td><td><ix:nonFraction id="c" name="us-gaap:Revenues" contextRef="seg" unitRef="usd" scale="6">300</ix:nonFraction></td></tr>
 <tr><td>Operating loss</td><td>(<ix:nonFraction id="d" name="us-gaap:OperatingIncomeLoss" contextRef="d25" unitRef="usd" scale="6" sign="-">45.5</ix:nonFraction>)</td></tr>
 <tr><td>Other</td><td><ix:nonFraction id="e" name="us-gaap:OtherNonoperatingIncomeExpense" contextRef="d25" unitRef="usd" scale="6" format="ixt:fixed-zero">—</ix:nonFraction></td></tr>
 <tr><td>Earnings per share</td><td><ix:nonFraction id="f" name="us-gaap:EarningsPerShareBasic" contextRef="d25" unitRef="eps" decimals="2">2.31</ix:nonFraction></td></tr>
 <tr><td>Total assets</td><td><ix:nonFraction id="g" name="us-gaap:Assets" contextRef="i25" unitRef="usd" scale="9">3.5</ix:nonFraction></td></tr>
 <tr><td>Missing</td><td><ix:nonFraction id="h" name="us-gaap:X" contextRef="d25" unitRef="usd" xsi:nil="true"/></td></tr>
 <tr><td>Bad</td><td><ix:nonFraction id="i" name="us-gaap:Y" contextRef="nope" unitRef="usd">7</ix:nonFraction></td></tr>
</table>
<p>Revenue was <ix:nonFraction id="j" name="us-gaap:Revenues" contextRef="d25" unitRef="usd" scale="6">1,250</ix:nonFraction> in total.</p>
</body></html>"""


@pytest.fixture
def parsed(tmp_path):
    path = tmp_path / "f.htm"
    path.write_text(DOC, encoding="utf-8")
    return parse_filing(path)


def by_id(parsed):
    return {f.element_id: f for f in parsed.facts}


def test_scale_is_applied_so_millions_become_units(parsed):
    f = by_id(parsed)
    assert f["a"].value == 1_250_000_000 and f["b"].value == 1_000_000_000 and f["g"].value == 3_500_000_000
    assert f["a"].text == "1,250" and f["a"].scale == 6                       # the printed text and scale are kept


def test_the_sign_attribute_makes_a_printed_bracket_number_negative(parsed):
    assert by_id(parsed)["d"].value == -45_500_000


def test_a_dash_is_zero_and_per_share_units_are_kept(parsed):
    f = by_id(parsed)
    assert f["e"].value == 0.0
    assert f["f"].value == 2.31 and f["f"].unit == "iso4217:USD/xbrli:shares"


def test_periods_are_read_exactly_for_durations_and_instants(parsed):
    f = by_id(parsed)
    assert (f["a"].period.kind, f["a"].period.start, f["a"].period.end) == ("duration", "2024-10-01", "2025-09-30")
    assert (f["g"].period.kind, f["g"].period.end) == ("instant", "2025-09-30")


def test_a_breakdown_is_recorded_so_it_is_not_mistaken_for_the_company_total(parsed):
    f = by_id(parsed)
    assert f["c"].dimensions == (("us-gaap:StatementBusinessSegmentsAxis", "co:EuropeMember"),)
    assert f["a"].dimensions == ()


def test_each_table_fact_keeps_its_row_label_and_table_but_text_facts_have_none(parsed):
    f = by_id(parsed)
    assert f["a"].row_label == "Net sales" and f["a"].table_index == 0 and f["c"].row_label == "Europe net sales"
    assert f["j"].row_label is None and f["j"].table_index is None


def test_nil_and_unusable_facts_are_skipped_and_counted_not_guessed(parsed):
    ids = by_id(parsed)
    assert "h" not in ids and "i" not in ids
    assert parsed.skipped == {"nil": 1, "unknown context": 1}


@pytest.mark.parametrize("text,sign,scale,fmt,expected", [
    ("1,234.5", None, 0, None, 1234.5), ("1.234,5", None, 0, "ixt:num-comma-decimal", 1234.5),
    ("12", "-", 3, None, -12000.0), ("—", None, 6, None, 0.0), ("seven", None, 0, None, None), ("$ 5", None, 2, None, 500.0)])
def test_parse_number(text, sign, scale, fmt, expected):
    assert parse_number(text, sign=sign, scale=scale, fmt=fmt) == expected


def test_the_store_replaces_a_filings_facts_instead_of_duplicating_them(parsed, tmp_path):
    conn = store.connect(tmp_path / "facts.db")
    for _ in range(2):
        store.add_filing(conn, accession="A-1", cik="1", ticker="X", company="X Corp", source="f.htm", facts=parsed.facts)
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == len(parsed.facts)
    assert conn.execute("SELECT value FROM facts WHERE element_id='a'").fetchone()[0] == 1_250_000_000


def test_a_tables_title_is_the_last_heading_before_it_and_indexes_follow_document_order(tmp_path):
    body = DOC.replace("<p>CONSOLIDATED STATEMENTS OF OPERATIONS (in millions, except per-share amounts)</p>",
                       "<p>Some intro sentence that is not a heading at all, just ordinary prose here.</p>"
                       "<div><span>CONSOLIDATED STATEMENTS OF OPERATIONS</span></div>")
    body = body.replace("</table>\n<p>Revenue", "</table><table><tr><td>Cash</td><td><ix:nonFraction id=\"z\" name=\"us-gaap:Cash\" "
                        "contextRef=\"i25\" unitRef=\"usd\">5</ix:nonFraction></td></tr></table>\n<p>Revenue")
    path = tmp_path / "g.htm"
    path.write_text(body, encoding="utf-8")
    f = {x.element_id: x for x in parse_filing(path).facts}
    assert f["a"].table_title == "CONSOLIDATED STATEMENTS OF OPERATIONS" and f["a"].table_index == 0
    assert f["z"].table_index == 1 and f["z"].table_title == "CONSOLIDATED STATEMENTS OF OPERATIONS"
