"""Context budgeting for prompts.

Token counts are estimated, not exact: Gemini and Groq use different tokenizers and neither
is available offline. The estimate (1 token per 3 characters) deliberately over-counts for
English, so trimming happens a little early rather than the request overflowing. Exact
usage is still recorded afterwards from each provider's usage metadata.
"""

import math
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 3)


def fit_to_budget(
    ranked: list[T], render: Callable[[T], str], budget_tokens: int, reserved_tokens: int
) -> tuple[list[T], list[T]]:
    """Keep items in rank order (best first, so the most relevant text sits at the start
    of the context) until the budget is used; drop the lowest-ranked remainder."""
    available = budget_tokens - reserved_tokens
    kept: list[T] = []
    used = 0
    for i, item in enumerate(ranked):
        cost = estimate_tokens(render(item))
        if used + cost > available:
            return kept, ranked[i:]
        kept.append(item)
        used += cost
    return kept, []
