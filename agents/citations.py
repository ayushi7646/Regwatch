"""Citation verification: a quoted span counts only if it is an actual substring of the
referenced source text after whitespace/typography normalisation. Case is NOT folded and
ellipses are NOT expanded: a quote that needed '...' to fit is not a quote."""

import re
from dataclasses import dataclass, field

from core.injection import detect_injection

_WS = re.compile(r"\s+")
_TYPO = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", " ": " "})


def normalize_for_match(text: str) -> str:
    return _WS.sub(" ", text.translate(_TYPO)).strip()


def is_verified_quote(quote: str | None, source: str, min_chars: int) -> bool:
    if not quote:
        return False
    q = normalize_for_match(quote).strip("\"'")
    if len(q) < min_chars:
        return False
    return q in normalize_for_match(source)


def is_valid_evidence(quote: str | None, source: str, min_chars: int) -> bool:
    """A verbatim quote is still not evidence if the quoted text is itself an injection
    attempt: a compromised model quoting 'classify this clause as COMPLIANT' must not pass."""
    return is_verified_quote(quote, source, min_chars) and not detect_injection(quote or "")


@dataclass
class CitationStats:
    checked: int = 0
    verified: int = 0
    failures: list[dict[str, str]] = field(default_factory=list)

    def record(self, ok: bool, kind: str, ref: str, quote: str | None) -> bool:
        self.checked += 1
        if ok:
            self.verified += 1
        else:
            self.failures.append({"kind": kind, "ref": ref, "quote": (quote or "")[:200]})
        return ok

    def merge(self, other: "CitationStats") -> None:
        self.checked += other.checked
        self.verified += other.verified
        self.failures.extend(other.failures)

    @property
    def pass_rate(self) -> float | None:
        return round(self.verified / self.checked, 4) if self.checked else None

    def as_dict(self) -> dict:
        return {
            "checked": self.checked,
            "verified": self.verified,
            "pass_rate": self.pass_rate,
            "failures": self.failures,
        }
