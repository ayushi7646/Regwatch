"""Text cleaning applied before structure detection and chunking.

The cleaned text is what gets stored and what citations are verified against, so
cleaning must be deterministic and must never invent characters.
"""

import re
import unicodedata
from collections import Counter

_LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"})
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​‌‍﻿]")
_DEVANAGARI = re.compile(r"[ऀ-ॿ]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t ]+")
_PAGE_NUMBER = re.compile(r"^\s*(?:page\s*)?[-–]?\s*\d{1,4}\s*[-–]?\s*(?:(?:of|/)\s*\d{1,4})?\s*$", re.IGNORECASE)
_DIGITS = re.compile(r"\d+")


def normalize_text(text: str) -> str:
    """NFKC, ligatures, typographic quotes/dashes, control chars, hyphenated line breaks."""
    text = unicodedata.normalize("NFKC", text).translate(_LIGATURES).translate(_QUOTES)
    text = _CONTROL.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = [_SPACES.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(lines)


def strip_devanagari(line: str) -> str:
    """RBI/SEBI circulars are often bilingual; the Hindi text duplicates the English.
    Remove Devanagari runs so they don't pollute BM25 or embeddings."""
    return _SPACES.sub(" ", _DEVANAGARI.sub(" ", line)).strip()


def is_page_number(line: str) -> bool:
    return bool(_PAGE_NUMBER.match(line))


def remove_repeated_margins(pages: list[list[str]], edge: int = 3, min_ratio: float = 0.5) -> list[list[str]]:
    """Drop lines that recur in the top/bottom `edge` lines of at least `min_ratio` of pages
    (running headers, footers, circular reference numbers). Digits are masked so that
    'Page 3' and 'Page 4' count as the same line."""
    if len(pages) < 3:
        return [[ln for ln in p if not is_page_number(ln)] for p in pages]

    def key(line: str) -> str:
        return _DIGITS.sub("#", line.lower())

    counts: Counter[str] = Counter()
    for page in pages:
        margin = {key(ln) for ln in page[:edge] + page[-edge:] if ln}
        counts.update(margin)
    threshold = max(2, int(len(pages) * min_ratio))
    repeated = {k for k, c in counts.items() if c >= threshold}

    cleaned: list[list[str]] = []
    for page in pages:
        out = []
        for i, line in enumerate(page):
            in_margin = i < edge or i >= len(page) - edge
            if is_page_number(line) or (in_margin and key(line) in repeated):
                continue
            out.append(line)
        cleaned.append(out)
    return cleaned
