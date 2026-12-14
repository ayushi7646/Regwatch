"""Hybrid retrieval: dense + BM25 -> RRF -> cross-encoder rerank -> threshold.

Degradation ladder:
* embedding model or dense search fails  -> BM25-only (flagged `degraded`)
* reranker fails                          -> RRF order, no threshold (flagged `degraded`)
* Qdrant unreachable                      -> DependencyUnavailableError (HTTP 503)
"""

import asyncio
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from enum import StrEnum

import asyncpg
import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm
from qdrant_client.http.exceptions import ResponseHandlingException

from core.cache import Cache, build_key
from core.config import Settings
from core.db import get_meta
from core.errors import DependencyUnavailableError
from ingestion.embedding import Embedder
from ingestion.store import DENSE, SPARSE, check_embedding_model
from retrieval.bm25 import BM25Encoder
from retrieval.reranker import Reranker
from retrieval.rrf import reciprocal_rank_fusion

log = structlog.get_logger("retrieval")


class Mode(StrEnum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


@dataclass(frozen=True)
class Filters:
    doc_type: str = "policy"
    effective_on: date | None = None  # only documents effective on/before this date (or undated)

    def to_qdrant(self) -> qm.Filter:
        must: list[qm.Condition] = [qm.FieldCondition(key="doc_type", match=qm.MatchValue(value=self.doc_type))]
        if self.effective_on is not None:
            must.append(
                qm.Filter(
                    should=[
                        qm.FieldCondition(
                            key="effective_date",
                            range=qm.DatetimeRange(lte=f"{self.effective_on.isoformat()}T23:59:59Z"),
                        ),
                        qm.IsNullCondition(is_null=qm.PayloadField(key="effective_date")),
                    ]
                )
            )
        return qm.Filter(must=must)


@dataclass
class Candidate:
    chunk_id: str
    doc_id: str
    title: str
    section: str | None
    clause: str | None
    page: int | None
    text: str
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


@dataclass
class RetrievalResult:
    query: str
    mode: str
    candidates: list[Candidate]  # passed the threshold (top rerank_k)
    rejected: list[Candidate]  # in the top rerank_k but below threshold; kept for explainability
    degraded: bool = False
    degradation_reasons: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def matched(self) -> bool:
        return bool(self.candidates)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RetrievalResult":
        return cls(
            **{
                **d,
                "candidates": [Candidate(**c) for c in d["candidates"]],
                "rejected": [Candidate(**c) for c in d["rejected"]],
            }
        )


class HybridRetriever:
    def __init__(
        self,
        *,
        qdrant: AsyncQdrantClient,
        pool: asyncpg.Pool,
        settings: Settings,
        bm25: BM25Encoder,
        embedder: Embedder | None,
        reranker: Reranker | None,
        cache: Cache,
    ) -> None:
        self.qdrant = qdrant
        self.pool = pool
        self.settings = settings
        self.bm25 = bm25
        self.embedder = embedder
        self.reranker = reranker
        self.cache = cache

    async def _qdrant_call(self, coro_factory, what: str):
        try:
            return await asyncio.wait_for(coro_factory(), timeout=self.settings.qdrant_timeout_s)
        except (ResponseHandlingException, ConnectionError, OSError, TimeoutError) as exc:
            raise DependencyUnavailableError("Qdrant", f"{what} failed ({type(exc).__name__})") from exc

    async def _query_vector(self, query: str) -> list[float]:
        if self.embedder is None:
            raise RuntimeError("embedding model not loaded")
        key = build_key("qemb", self.embedder.model_id, self.settings.embedding_query_prefix, query)
        cached = await self.cache.get_json(key)
        if cached is not None:
            return cached
        vec = await asyncio.to_thread(self.embedder.embed_query, query)
        await self.cache.set_json(key, vec, self.settings.cache_ttl_embedding_s)
        return vec

    async def _dense(self, query: str, flt: qm.Filter) -> list[qm.ScoredPoint]:
        vec = await self._query_vector(query)
        res = await self._qdrant_call(
            lambda: self.qdrant.query_points(
                self.settings.qdrant_collection,
                query=vec,
                using=DENSE,
                query_filter=flt,
                limit=self.settings.retrieval_candidates,
                with_payload=True,
            ),
            "dense search",
        )
        return res.points

    async def _sparse(self, query: str, flt: qm.Filter) -> list[qm.ScoredPoint]:
        idx, vals = self.bm25.encode_query(query)
        if not idx:
            return []
        res = await self._qdrant_call(
            lambda: self.qdrant.query_points(
                self.settings.qdrant_collection,
                query=qm.SparseVector(indices=idx, values=vals),
                using=SPARSE,
                query_filter=flt,
                limit=self.settings.retrieval_candidates,
                with_payload=True,
            ),
            "BM25 search",
        )
        return res.points

    async def retrieve(
        self, query: str, filters: Filters | None = None, mode: Mode = Mode.HYBRID_RERANK
    ) -> RetrievalResult:
        filters = filters or Filters()
        s = self.settings
        if self.embedder is not None and mode != Mode.BM25:
            await check_embedding_model(self.pool, self.embedder.model_id)
        index_version = await get_meta(self.pool, "index_version") or "0"
        key = build_key(
            "retr",
            query,
            asdict(filters),
            mode.value,
            index_version,
            self.embedder.model_id if self.embedder else None,
            self.reranker.model_id if self.reranker else None,
            s.retrieval_candidates,
            s.rrf_k,
            s.rerank_top_k,
            s.rerank_threshold,
        )
        cached = await self.cache.get_json(key)
        if cached is not None:
            return RetrievalResult.from_dict(cached)

        result = await self._retrieve_uncached(query, filters, mode)
        if not result.degraded:  # never cache a degraded answer
            await self.cache.set_json(key, result.to_dict(), s.cache_ttl_retrieval_s)
        return result

    async def _retrieve_uncached(self, query: str, filters: Filters, mode: Mode) -> RetrievalResult:
        s = self.settings
        flt = filters.to_qdrant()
        timings: dict[str, float] = {}
        reasons: list[str] = []
        dense_pts: list[qm.ScoredPoint] = []
        sparse_pts: list[qm.ScoredPoint] = []

        if mode in (Mode.DENSE, Mode.HYBRID, Mode.HYBRID_RERANK):
            t = time.perf_counter()
            try:
                if self.embedder is None:
                    raise RuntimeError("embedding model not loaded")
                dense_pts = await self._dense(query, flt)
            except DependencyUnavailableError:
                if mode == Mode.DENSE:
                    raise
                reasons.append("dense_search_failed")  # BM25 attempt below decides if Qdrant is really down
            except Exception as exc:
                if mode == Mode.DENSE:
                    raise
                log.warning("dense_retrieval_failed_falling_back_to_bm25", error=type(exc).__name__)
                reasons.append(f"dense_unavailable:{type(exc).__name__}")
            timings["dense_ms"] = round((time.perf_counter() - t) * 1000, 2)

        if mode in (Mode.BM25, Mode.HYBRID, Mode.HYBRID_RERANK):
            t = time.perf_counter()
            sparse_pts = await self._sparse(query, flt)
            timings["bm25_ms"] = round((time.perf_counter() - t) * 1000, 2)

        payloads = {p.payload["chunk_id"]: p.payload for p in [*dense_pts, *sparse_pts]}
        dense_ids = [p.payload["chunk_id"] for p in dense_pts]
        sparse_ids = [p.payload["chunk_id"] for p in sparse_pts]
        rankings = [r for r in (dense_ids, sparse_ids) if r]
        fused = reciprocal_rank_fusion(rankings, k=s.rrf_k, limit=s.retrieval_candidates)

        cands = []
        for cid, score in fused:
            p = payloads[cid]
            cands.append(
                Candidate(
                    chunk_id=cid,
                    doc_id=p["doc_id"],
                    title=p["title"],
                    section=p.get("section"),
                    clause=p.get("clause"),
                    page=p.get("page"),
                    text=p["text"],
                    dense_rank=dense_ids.index(cid) + 1 if cid in dense_ids else None,
                    bm25_rank=sparse_ids.index(cid) + 1 if cid in sparse_ids else None,
                    rrf_score=round(score, 6),
                )
            )

        if mode != Mode.HYBRID_RERANK:
            return RetrievalResult(query, mode.value, cands[: s.rerank_top_k], [], bool(reasons), reasons, timings)

        t = time.perf_counter()
        try:
            if self.reranker is None:
                raise RuntimeError("reranker not loaded")
            scores = await asyncio.to_thread(self.reranker.score, query, [c.text for c in cands])
        except Exception as exc:
            log.warning("rerank_failed_using_rrf_order", error=type(exc).__name__)
            reasons.append(f"rerank_unavailable:{type(exc).__name__}")
            return RetrievalResult(query, "hybrid", cands[: s.rerank_top_k], [], True, reasons, timings)
        timings["rerank_ms"] = round((time.perf_counter() - t) * 1000, 2)

        for c, sc in zip(cands, scores, strict=True):
            c.rerank_score = round(sc, 4)
        top = sorted(cands, key=lambda c: c.rerank_score or 0.0, reverse=True)[: s.rerank_top_k]
        passed = [c for c in top if (c.rerank_score or 0.0) >= s.rerank_threshold]
        rejected = [c for c in top if (c.rerank_score or 0.0) < s.rerank_threshold]
        actual_mode = "bm25_rerank" if reasons else mode.value
        return RetrievalResult(query, actual_mode, passed, rejected, bool(reasons), reasons, timings)
