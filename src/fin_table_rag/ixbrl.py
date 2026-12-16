"""Read the numbers of an inline-XBRL filing exactly.

Every number in a modern 10-K's financial statements is wrapped in an <ix:nonFraction> tag that names
the concept, points to a context (the period, and any breakdown such as a segment) and a unit, and states
the scale and sign. Reading those tags is exact: no OCR and no guessing. Each fact also keeps where it sat
in the document (its table, the row label) so a retriever and a human can find it again.

Namespaces are ignored (only local names are compared) because filers and years use different prefixes.
"""

from __future__ import annotations

import re
from decimal import Decimal
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree

_NUMBER = re.compile(r"^-?\(?\$?\d[\d,]*(?:\.\d+)?\)?$")
_DASHES = {"-", "—", "–", "−", "— ", "&#8212;"}
MAX_TITLE_CHARS = 200


@dataclass(frozen=True)
class Period:
    kind: str  # duration | instant | forever
    start: str | None
    end: str | None  # for an instant, the date itself


@dataclass(frozen=True)
class Fact:
    element_id: str
    concept: str  # e.g. us-gaap:Revenues
    value: float  # in units, after scale and sign
    text: str  # as printed
    scale: int
    decimals: str | None
    unit: str  # e.g. iso4217:USD, xbrli:shares, iso4217:USD/xbrli:shares
    period: Period
    dimensions: tuple[tuple[str, str], ...]  # (axis, member); empty for the entity-wide figure
    table_index: int | None
    row_label: str | None
    table_title: str | None


@dataclass
class Parsed:
    facts: list[Fact] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)  # reason -> count


def _local(el) -> str:
    tag = el.tag
    return etree.QName(tag).localname if isinstance(tag, str) else ""


def _text(el) -> str:
    return " ".join("".join(el.itertext()).split())


def parse_number(text: str, *, sign: str | None, scale: int, fmt: str | None) -> float | None:
    """The printed number as a value in units, or None if it is not a number.

    In inline XBRL the sign is carried by the sign attribute; printed brackets sit outside the tag."""
    raw = text.strip().replace("\u00a0", "").replace(" ", "").replace("$", "")
    if raw in _DASHES or (fmt and ("fixed-zero" in fmt or "zerodash" in fmt)):
        magnitude = Decimal(0)
    else:
        raw = raw.strip("()")
        raw = raw.replace(".", "").replace(",", ".") if fmt and "comma-decimal" in fmt else raw.replace(",", "")
        if not re.fullmatch(r"\d+(?:\.\d+)?|\.\d+", raw):
            return None
        magnitude = Decimal(raw)
    value = float(magnitude * Decimal(10) ** scale)
    return -value if sign == "-" else value


def _contexts(root) -> dict[str, tuple[Period, tuple[tuple[str, str], ...]]]:
    out = {}
    for ctx in root.iter():
        if _local(ctx) != "context":
            continue
        start = end = instant = None
        dims = []
        for el in ctx.iter():
            name = _local(el)
            if name == "startDate":
                start = _text(el)
            elif name == "endDate":
                end = _text(el)
            elif name == "instant":
                instant = _text(el)
            elif name in ("explicitMember", "typedMember"):
                dims.append((el.get("dimension", ""), _text(el)))
        if instant:
            period = Period("instant", None, instant)
        elif start and end:
            period = Period("duration", start, end)
        else:
            period = Period("forever", None, None)
        out[ctx.get("id")] = (period, tuple(sorted(dims)))
    return out


def _units(root) -> dict[str, str]:
    out = {}
    for unit in root.iter():
        if _local(unit) != "unit":
            continue
        divide = [el for el in unit.iter() if _local(el) == "divide"]
        if divide:
            num = [_text(m) for m in divide[0].iter() if _local(m) == "measure"]
            parts = num[:1] + ["/" + m for m in num[1:2]]
            out[unit.get("id")] = "".join(parts) if len(num) < 2 else f"{num[0]}/{num[1]}"
        else:
            out[unit.get("id")] = "*".join(_text(m) for m in unit.iter() if _local(m) == "measure")
    return out


def _table_of(el):
    row = table = None
    for anc in el.iterancestors():
        name = _local(anc)
        if name == "tr" and row is None:
            row = anc
        elif name == "table":
            table = anc
            break
    return row, table


def _row_label(row, fact_el) -> str | None:
    for cell in row:
        if _local(cell) not in ("td", "th"):
            continue
        if fact_el in cell.iterdescendants():
            continue
        label = _text(cell)
        if label and not _NUMBER.match(label.replace("$", "").replace(" ", "")) and label not in _DASHES:
            return label
    return None


_INLINE = {"span", "b", "i", "u", "font", "br", "a", "strong", "em", "sup", "sub"}
_HEADING_WORDS = re.compile(r"\b(consolidated|statements?|balance sheets?|note \d+|segment|supplemental|schedule|table of contents)\b", re.I)


_NOT_TITLES = re.compile(
    r"^(table of contents|index|part\s+[ivx]+\b.*|item\s+\d+[a-c]?\b.*|notes to (the )?consolidated financial statements|"
    r"see accompanying.*|see notes.*|\(continued\)|\d+|\(in (millions|thousands|billions).*\)|signatures?)$", re.I)


def _is_heading(text: str) -> bool:
    if _NOT_TITLES.match(text.strip()):
        return False
    letters = [c for c in text if c.isalpha()]
    if not letters or len(text) > MAX_TITLE_CHARS or len(text) < 4:
        return False
    return (sum(c.isupper() for c in letters) / len(letters) > 0.8) or bool(_HEADING_WORDS.search(text))


def _table_titles(root) -> dict[int, str]:
    """For each table, the last heading-like line before it in document order ("CONSOLIDATED BALANCE SHEETS")."""
    titles: dict[int, str] = {}
    last = None
    in_table = 0
    for event, el in etree.iterwalk(root, events=("start", "end")):
        name = _local(el)
        if name == "table":
            in_table += 1 if event == "start" else -1
            if event == "start":
                titles[id(el)] = last
            continue
        if event == "start" and not in_table and name in ("p", "div", "span") and all(_local(c) in _INLINE for c in el):
            text = _text(el)
            if _is_heading(text):
                last = text
    return {k: v for k, v in titles.items() if v}


def parse_filing(path: str | Path) -> Parsed:
    """Every numeric fact of the document, with its period, unit, and place in the document."""
    parser = etree.XMLParser(recover=True, huge_tree=True, resolve_entities=False)
    root = etree.parse(str(path), parser).getroot()
    contexts, units = _contexts(root), _units(root)
    # lxml makes element proxies on demand, so id() is stable only while a reference is held: keep every table in a list
    tables = [e for e in root.iter() if _local(e) == "table"]
    table_ids = {id(t): i for i, t in enumerate(tables)}  # document order
    titles = _table_titles(root)
    result = Parsed()

    def skip(reason: str):
        result.skipped[reason] = result.skipped.get(reason, 0) + 1

    for n, el in enumerate(e for e in root.iter() if _local(e) == "nonFraction"):
        if el.get("{http://www.w3.org/2001/XMLSchema-instance}nil") == "true":
            skip("nil")
            continue
        ctx = contexts.get(el.get("contextRef"))
        if ctx is None:
            skip("unknown context")
            continue
        try:
            scale = int(el.get("scale") or 0)
        except ValueError:
            skip("bad scale")
            continue
        text = _text(el)
        value = parse_number(text, sign=el.get("sign"), scale=scale, fmt=el.get("format"))
        if value is None:
            skip("not a number")
            continue
        row, table = _table_of(el)
        index = label = title = None
        if table is not None:
            index = table_ids[id(table)]
            title = titles.get(id(table))
            label = _row_label(row, el) if row is not None else None
        result.facts.append(Fact(
            el.get("id") or f"n{n}", el.get("name", ""), value, text, scale, el.get("decimals"),
            units.get(el.get("unitRef"), el.get("unitRef") or ""), ctx[0], ctx[1], index, label, title))
    return result
