from fin_table_rag import analysis

Q = {"kind": "change", "scale": 0, "gold": {"value": 100.0, "previous_value": 60.0, "percent_change": 66.7}}


def row(reply, *, correct=False, refused=False, refusal=None):
    return {"correct": correct, "refused": refused, "reply": reply, "trace": {"refusal": refusal}}


def test_a_correct_row_is_not_a_miss():
    assert analysis.classify(Q, row({"value_usd": 100.0}, correct=True)) is None


def test_causes_are_told_apart():
    assert analysis.classify(Q, row(None, refused=True, refusal="no figure for 2031")) == "refused_answerable: no figure for"
    assert analysis.classify(Q, row({"value_usd": 100.0, "previous_value_usd": 5.0})) == "wrong_period"
    assert analysis.classify(Q, row({"value_usd": 100.0, "previous_value_usd": 60.0})) == "arithmetic"
    assert analysis.classify(Q, row({"value_usd": 7.0})) == "wrong_line_item"
    assert analysis.classify({**Q, "kind": "unanswerable", "gold": {"refuse": True}}, row({"value_usd": 1.0})) == "not_refused"
