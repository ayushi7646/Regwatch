"""Retrieval metrics over the golden set. Shared by scripts/evaluate.py and the regression tests.

A retrieved chunk is relevant to an expected clause when it belongs to the same document and
its clause list contains that clause (chunks can hold several clauses of one section).
"""

import json
from dataclasses import dataclass
from pathlib import Path

from retrieval.retriever import Candidate, HybridRetriever, Mode


@dataclass(frozen=True)
class GoldenItem:
    id: str
    obligation: str
    expected: tuple[tuple[str, str], ...]  # (doc_id, clause)
    expected_label: str


def load_golden(path: Path) -> list[GoldenItem]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        GoldenItem(
            i["id"],
            i["obligation"],
            tuple((c["doc_id"], c["clause"]) for c in i["expected_clauses"]),
            i["expected_label"],
        )
        for i in data["items"]
    ]


def is_relevant(c: Candidate, expected: tuple[tuple[str, str], ...]) -> bool:
    clauses = set((c.clause or "").split(","))
    return any(c.doc_id == doc and clause in clauses for doc, clause in expected)


def recall_at_k(ranked: list[Candidate], expected: tuple[tuple[str, str], ...], k: int) -> float:
    """Fraction of expected clauses covered by the top-k chunks."""
    top = ranked[:k]
    found = sum(
        1 for doc, clause in expected if any(c.doc_id == doc and clause in (c.clause or "").split(",") for c in top)
    )
    return found / len(expected)


def reciprocal_rank(ranked: list[Candidate], expected: tuple[tuple[str, str], ...], k: int) -> float:
    for i, c in enumerate(ranked[:k], start=1):
        if is_relevant(c, expected):
            return 1.0 / i
    return 0.0


def ranked_top(result_candidates: list[Candidate], rejected: list[Candidate], mode: Mode) -> list[Candidate]:
    """For the reranked mode the threshold is evaluated separately, so ranking quality is
    measured on all top-k reranked chunks, passed or not."""
    if mode == Mode.HYBRID_RERANK:
        return sorted(result_candidates + rejected, key=lambda c: c.rerank_score or float("-inf"), reverse=True)
    return result_candidates


async def evaluate_retrieval(retriever: HybridRetriever, items: list[GoldenItem], mode: Mode, k: int) -> dict:
    per_item = []
    for item in items:
        if not item.expected:
            continue
        res = await retriever.retrieve(item.obligation, mode=mode)
        ranked = ranked_top(res.candidates, res.rejected, mode)
        per_item.append(
            {
                "id": item.id,
                "recall": recall_at_k(ranked, item.expected, k),
                "rr": reciprocal_rank(ranked, item.expected, k),
                "top": [f"{c.doc_id}#{c.clause}" for c in ranked[:k]],
                "degraded": res.degraded,
            }
        )
    n = len(per_item)
    return {
        "mode": mode.value,
        "k": k,
        "n": n,
        f"recall@{k}": round(sum(p["recall"] for p in per_item) / n, 4),
        f"hit_rate@{k}": round(sum(1 for p in per_item if p["rr"] > 0) / n, 4),
        "mrr": round(sum(p["rr"] for p in per_item) / n, 4),
        "degraded_queries": sum(p["degraded"] for p in per_item),
        "items": per_item,
    }
