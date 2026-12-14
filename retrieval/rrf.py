"""Reciprocal Rank Fusion, implemented here rather than via a library so every fused
score can be explained:  score(d) = sum over rankers r of  1 / (k + rank_r(d)),  rank 1-based.

Why RRF: dense cosine scores and BM25 scores live on incomparable scales; RRF uses only
ranks, so no score normalisation is needed. k dampens the head: with k=60 the gap between
rank 1 and rank 2 is small, so one ranker cannot dominate on the strength of a single hit.
"""

from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60, limit: int | None = None
) -> list[tuple[str, float]]:
    if k < 1:
        raise ValueError("k must be >= 1")
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:  # a ranker listing the same id twice counts once, at its best rank
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            best_rank[doc_id] = min(best_rank.get(doc_id, rank), rank)
    # Deterministic tie-break: higher score, then better best-rank, then id.
    fused = sorted(scores.items(), key=lambda kv: (-kv[1], best_rank[kv[0]], kv[0]))
    return fused[:limit] if limit is not None else fused
