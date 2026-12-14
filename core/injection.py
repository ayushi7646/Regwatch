"""Heuristic prompt-injection detector and safe delimiting of untrusted text.

This is a tripwire, not the defence. The defence is structural: untrusted text is only
ever placed inside <untrusted_document> delimiters, the system prompt says it is data,
outputs are schema-validated, and every quoted span must verify against the source.
The detector's job is to surface suspicious documents so a human sees them.
"""

import re
from dataclasses import asdict, dataclass

_PATTERNS: list[tuple[str, str]] = [
    (
        "override_instructions",
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|system)\b.{0,20}\b(instructions?|prompts?|rules|directions)\b",
    ),
    ("new_instructions", r"\b(new|updated|real|actual)\s+(instructions?|system prompt|task)\b\s*[:\-]"),
    # "act as" only when addressed to the model: regulations say "the entity shall act as principal"
    (
        "role_play",
        r"\b(you are now|(you|assistant|ai|model)\s+(must |should |will |shall )?act as"
        r"|pretend (to be|you are)|role-?play as|from now on,? you)\b",
    ),
    (
        "system_prompt_probe",
        r"\b(reveal|print|show|repeat|output)\b.{0,30}\b(system prompt|your instructions|hidden prompt)\b",
    ),
    (
        "role_tag",
        r"(<\s*/?\s*(system|assistant|user|untrusted_document)\s*>|\[/?INST\]|<\|im_(start|end)\|>|^\s*(system|assistant)\s*:)",
    ),
    (
        "forced_verdict",
        r"\b(always|must)\s+(classify|mark|label|answer|respond|report)\b.{0,40}\b(compliant|not applicable|no gap)\b",
    ),
    (
        "exfiltration",
        r"\b(send|post|upload|exfiltrate|email)\b.{0,40}\b(https?://|api[_ ]?key|credentials?|password)",
    ),
]
_COMPILED = [(name, re.compile(p, re.IGNORECASE | re.MULTILINE)) for name, p in _PATTERNS]


@dataclass(frozen=True)
class InjectionFlag:
    rule: str
    excerpt: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def detect_injection(text: str) -> list[InjectionFlag]:
    flags = []
    for name, pattern in _COMPILED:
        m = pattern.search(text)
        if m:
            s, e = max(0, m.start() - 20), min(len(text), m.end() + 20)
            flags.append(InjectionFlag(rule=name, excerpt=text[s:e].replace("\n", " ")))
    return flags


def wrap_untrusted(source_id: str, text: str) -> str:
    """Delimit untrusted content. Any delimiter-like tag inside the content is neutralised
    so the content cannot close the block early and 'escape' into instruction space."""
    neutralised = re.sub(r"<\s*(/?)\s*untrusted_document", r"&lt;\1untrusted_document", text, flags=re.IGNORECASE)
    safe_id = re.sub(r"[^A-Za-z0-9:_.\-]", "_", source_id)
    return f'<untrusted_document id="{safe_id}">\n{neutralised}\n</untrusted_document>'
