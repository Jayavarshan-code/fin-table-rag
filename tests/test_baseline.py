import json

import numpy as np
import pytest

from fin_table_rag import baseline, score
from fin_table_rag.ollama import Embedder
from fin_table_rag.text import chunk_text, filing_text


# ---------- scoring: exact, no model ----------
def q(kind, gold, scale=6):
    return {"id": "x", "kind": kind, "gold": gold, "scale": scale}


def test_a_lookup_is_correct_within_the_rounding_the_filing_prints_and_flags_a_unit_slip():
    gold = {"value": 416_161_000_000.0}
    assert score.score(q("lookup", gold), {"answerable": True, "value_usd": 416_161_000_000})["correct"]
    assert score.score(q("lookup", gold), {"answerable": True, "value_usd": 416_161_400_000})["correct"]      # inside half a million
    slip = score.score(q("lookup", gold), {"answerable": True, "value_usd": 416_161_000})                    # forgot "in millions"
    assert not slip["correct"] and slip["unit_error"]
    assert not score.score(q("lookup", gold), {"answerable": True, "value_usd": 391_035_000_000})["correct"]


def test_a_change_needs_both_values_and_the_percent():
    gold = {"value": 120.0e6, "previous_value": 100.0e6, "percent_change": 20.0}
    ok = {"answerable": True, "value_usd": 120e6, "previous_value_usd": 100e6, "percent_change": 20.04}
    assert score.score(q("change", gold), ok)["correct"]
    assert not score.score(q("change", gold), {**ok, "percent_change": 25.0})["correct"]
    assert not score.score(q("change", gold), {**ok, "previous_value_usd": 90e6})["correct"]


def test_a_ratio_must_be_a_decimal_within_a_tenth_of_a_point_and_unanswerable_means_refusing():
    assert score.score(q("ratio", {"value": 0.276}), {"answerable": True, "ratio": 0.2765})["correct"]
    assert not score.score(q("ratio", {"value": 0.276}), {"answerable": True, "ratio": 27.6})["correct"]
    refuse = {"answerable": False, "value_usd": None}
    assert score.score(q("unanswerable", {"refuse": True}), refuse)["correct"]
    assert not score.score(q("unanswerable", {"refuse": True}), {"answerable": True, "value_usd": 5})["correct"]
    wrong = score.score(q("lookup", {"value": 5.0}), refuse)
    assert wrong["refused"] and not wrong["correct"]
    assert score.score(q("lookup", {"value": 5.0}), None)["unusable"]


def test_wilson_range_is_sensible():
    lo, hi = score.wilson(8, 10)
    assert 0.48 < lo < 0.5 and 0.9 < hi < 0.96 and score.wilson(0, 0) == (0.0, 0.0)


# ---------- reply parsing ----------
def test_numbers_written_as_text_are_read_and_junk_replies_are_unusable():
    r = baseline.parse_reply('noise {"answerable": true, "value_usd": "$416,161,000,000", "percent_change": "15.1%"} tail')
    assert r["value_usd"] == 416_161_000_000 and r["percent_change"] == 15.1
    assert baseline.parse_reply("no json") is None and baseline.parse_reply("[1,2]") is None


# ---------- text and chunks ----------
HTML = """<html><body><div style="display:none">HIDDEN</div><p>Intro paragraph.</p>
<table><tr><td>Net sales</td><td>$</td><td>1,250</td></tr><tr><td>Cost</td><td>900</td></tr></table><p>After.</p></body></html>"""


def test_filing_text_flattens_a_table_to_one_line_per_row_and_drops_hidden_text(tmp_path):
    f = tmp_path / "f.htm"
    f.write_text(HTML, encoding="utf-8")
    text = filing_text(f)
    assert "Net sales | $ | 1,250" in text.splitlines() and "Cost | 900" in text.splitlines()
    assert "HIDDEN" not in text and "Intro paragraph." in text


def test_chunks_overlap_cover_the_text_and_cut_at_line_breaks():
    text = "\n".join(f"line {i} " + "x" * 80 for i in range(100))
    chunks = chunk_text(text, size=1000, overlap=100)
    assert chunks[0].start == 0 and chunks[-1].end == len(text)
    assert all(c.text == text[c.start:c.end] for c in chunks)
    assert all(b.start < a.end for a, b in zip(chunks, chunks[1:]))          # overlap
    assert all(c.text.endswith("\n") for c in chunks[:-1])


# ---------- embedding cache ----------
class FakeEmbedServer:
    def __init__(self):
        self.calls = 0

    def __call__(self, request):
        import httpx
        self.calls += 1
        texts = json.loads(request.content)["input"]
        return httpx.Response(200, json={"embeddings": [[float(len(t)), 1.0, 0.0] for t in texts]})


def test_embeddings_are_cached_on_disk_so_a_repeat_call_makes_no_request(tmp_path):
    import httpx
    server = FakeEmbedServer()
    e = Embedder(tmp_path / "e.db", url="http://x", transport=httpx.MockTransport(server))
    first = e.documents(["alpha", "beta"])
    assert server.calls == 1 and first.shape == (2, 3)
    again = Embedder(tmp_path / "e.db", url="http://x", transport=httpx.MockTransport(server)).documents(["alpha", "beta"])
    assert server.calls == 1 and np.array_equal(first, again)


def test_a_dropped_server_raises_a_clear_error_after_keeping_finished_batches(tmp_path):
    import httpx
    from fin_table_rag.ollama import OllamaError
    state = {"n": 0}

    def flaky(request):
        state["n"] += 1
        if state["n"] == 2:
            raise httpx.ConnectError("tunnel gone")
        texts = json.loads(request.content)["input"]
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]] * len(texts)})

    e = Embedder(tmp_path / "e.db", url="http://x", batch=2, transport=httpx.MockTransport(flaky))
    with pytest.raises(OllamaError, match="tunnel"):
        e.documents(["a", "b", "c", "d"])
    count = e._db.execute("SELECT count(*) FROM vectors").fetchone()[0]
    assert count == 2                                                         # the first batch survived


# ---------- the run loop ----------
class Idx:
    class embedder:
        @staticmethod
        def queries(texts):
            return np.ones((len(texts), 2), np.float32)

    def search(self, ticker, qv, k=6):
        return [("A-1", "Net sales | 1,250 (in millions)", 0.9)]


class Chat:
    name = "fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def complete(self, system, user):
        self.calls += 1
        return self.reply


def test_run_scores_each_question_and_resumes_without_repeating_answered_ones(tmp_path):
    qs = [{"id": "a", "kind": "lookup", "ticker": "T", "question": "Q1", "gold": {"value": 1250e6}, "scale": 6},
          {"id": "b", "kind": "unanswerable", "ticker": "T", "question": "Q2", "gold": {"refuse": True}}]
    out = tmp_path / "o.jsonl"
    chat = Chat('{"answerable": true, "value_usd": 1250000000, "quote": "x"}')
    baseline.run(qs[:1], Idx(), chat, out, say=lambda s: None)
    baseline.run(qs, Idx(), chat, out, say=lambda s: None)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["a", "b"] and chat.calls == 2
    assert rows[0]["correct"] and not rows[1]["correct"]                      # it answered a question it should have refused
    text = baseline.report(out)
    assert "lookup" in text and "unanswerable" in text and "thousands" in text


def test_the_colab_notebook_is_valid_and_holds_no_token():
    from pathlib import Path
    nb = json.loads((Path(__file__).parent.parent / "colab" / "ollama_server.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert nb["nbformat"] == 4 and '["ollama", "serve"]' in code and "userdata.get(\"NGROK_TOKEN\")" in code
    assert "set_auth_token(\"" not in code and "2" * 20 not in code          # the token is read from Colab Secrets, never written here
