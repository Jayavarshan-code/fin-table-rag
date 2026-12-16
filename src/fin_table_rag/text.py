"""The plain text a standard RAG pipeline would index, and its chunks.

Tables are flattened one row per line ("Net sales | $ 416,161 | $ 391,035"), the usual generous baseline: the
numbers are present, but their period, unit and scale are only implied by headers far from the row."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from lxml import etree

BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table"}
CHUNK_CHARS, CHUNK_OVERLAP = 2400, 200  # the size chosen in the sec-risk-diff chunk sweep


def _local(el) -> str:
    return etree.QName(el.tag).localname if isinstance(el.tag, str) else ""


def filing_text(path: str | Path) -> str:
    root = etree.parse(str(path), etree.XMLParser(recover=True, huge_tree=True, resolve_entities=False)).getroot()
    out: list[str] = []

    def walk(el):
        name = _local(el)
        if name in ("header", "style", "script") or "display:none" in (el.get("style") or "").replace(" ", ""):
            if el.tail:
                out.append(el.tail)
            return
        if name == "tr":
            cells = [" ".join("".join(c.itertext()).split()) for c in el if _local(c) in ("td", "th")]
            line = " | ".join(c for c in cells if c)
            if line:
                out.append("\n" + line + "\n")
            if el.tail:
                out.append(el.tail)
            return
        if el.text and name not in ("table",):
            out.append(el.text)
        for child in el:
            walk(child)
        if name in BLOCK:
            out.append("\n")
        if el.tail:
            out.append(el.tail)

    walk(root)
    text = "".join(out).replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int
    end: int
    text: str


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Windows of about `size` characters, cut at a line break where one is near, overlapping by `overlap`."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind("\n", start + size // 2, end)
            end = cut + 1 if cut > 0 else end
        chunks.append(Chunk(len(chunks), start, end, text[start:end]))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks
