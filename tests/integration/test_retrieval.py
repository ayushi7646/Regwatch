"""Retrieval against the real policy corpus in Qdrant's engine, with test-double models.

The hashing embedder and overlap reranker are lexical stand-ins: these tests check the
*mechanics* (fusion, filters, threshold, fallbacks, caching, model checks), not quality.
Retrieval quality is measured by scripts/evaluate.py with the real models.
"""

import shutil
from datetime import date
from pathlib import Path

import asyncpg
import pytest
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis

from core.cache import Cache
from core.config import Settings
from core.errors import DependencyUnavailableError, EmbeddingModelMismatchError
from ingestion.pipeline import Ingestor
from ingestion.store import IndexStore, ensure_collection
from retrieval.bm25 import BM25Encoder
from retrieval.retriever import Filters, HybridRetriever, Mode
from tests.conftest import REDIS_URL, needs_pg
from tests.fakes import HashingEmbedder, OverlapReranker

pytestmark = [pytest.mark.integration, needs_pg]

DATA = Path(__file__).resolve().parents[2] / "data"


class BrokenEmbedder(HashingEmbedder):
    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("embedding service down")


def _settings(**kw: object) -> Settings:
    return Settings(_env_file=None, environment="test", qdrant_collection="test_chunks", rerank_threshold=0.5, **kw)


@pytest.fixture
async def corpus(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient, tmp_path: Path) -> None:
    s = _settings()
    await ensure_collection(qdrant, s.qdrant_collection, 384)
    ing = Ingestor(
        IndexStore(pg_pool, qdrant, s.qdrant_collection),
        HashingEmbedder(),
        BM25Encoder(s.bm25_k1, s.bm25_b, s.bm25_avg_doc_len),
        s,
    )
    await ing.ingest_paths([DATA / "policies"], "policy")
    bulletin = tmp_path / "bulletin.md"
    bulletin.write_text(
        "---\ndoc_id: test-bulletin\n---\n# Bulletin\n\n## 1. KYC\n\n1.1 Periodic updation of KYC "
        "shall be carried out once every two years for high risk customers.\n"
    )
    await ing.ingest_paths([bulletin], "bulletin")


def _retriever(pool: asyncpg.Pool, qdrant: AsyncQdrantClient, **kw: object) -> HybridRetriever:
    s = _settings()
    defaults = {"embedder": HashingEmbedder(), "reranker": OverlapReranker(), "cache": Cache(None, 1)}
    defaults.update(kw)
    return HybridRetriever(
        qdrant=qdrant,
        pool=pool,
        settings=s,
        bm25=BM25Encoder(s.bm25_k1, s.bm25_b, s.bm25_avg_doc_len),
        **defaults,
    )  # type: ignore[arg-type]


QUERY = "periodic updation of KYC once every two years for high risk customers"


@pytest.mark.usefixtures("corpus")
async def test_hybrid_rerank_finds_the_kyc_clause_and_only_policies(
    pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient
) -> None:
    res = await _retriever(pg_pool, qdrant).retrieve(QUERY)
    assert res.matched
    assert not res.degraded
    top = res.candidates[0]
    assert top.doc_id == "nw-kyc-policy"
    assert top.clause
    assert "6.1" in top.clause
    assert all(c.doc_id != "test-bulletin" for c in res.candidates + res.rejected)  # doc_type filter
    assert top.dense_rank is not None
    assert top.bm25_rank is not None
    assert top.rrf_score > 0
    assert set(res.timings_ms) == {"dense_ms", "bm25_ms", "rerank_ms"}


@pytest.mark.usefixtures("corpus")
@pytest.mark.parametrize("mode", list(Mode))
async def test_every_ablation_mode_runs(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient, mode: Mode) -> None:
    res = await _retriever(pg_pool, qdrant).retrieve(QUERY, mode=mode)
    assert res.candidates
    assert any(c.doc_id == "nw-kyc-policy" for c in res.candidates)
    if mode == Mode.BM25:
        assert all(c.dense_rank is None for c in res.candidates)
    if mode == Mode.DENSE:
        assert all(c.bm25_rank is None for c in res.candidates)


@pytest.mark.usefixtures("corpus")
async def test_unrelated_query_takes_no_match_path(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient) -> None:
    res = await _retriever(pg_pool, qdrant).retrieve("cricket world cup schedule and stadium seating capacity")
    assert not res.matched
    assert all((c.rerank_score or 0) < 0.5 for c in res.rejected)


@pytest.mark.usefixtures("corpus")
async def test_effective_date_filter(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient) -> None:
    r = _retriever(pg_pool, qdrant)
    # KYC policy is effective 2024-04-01; asking "as of" 2024-01-01 must exclude it.
    before = await r.retrieve(QUERY, Filters(effective_on=date(2024, 1, 1)))
    after = await r.retrieve(QUERY, Filters(effective_on=date(2024, 6, 1)))
    assert all(c.doc_id != "nw-kyc-policy" for c in before.candidates + before.rejected)
    assert any(c.doc_id == "nw-kyc-policy" for c in after.candidates)


@pytest.mark.usefixtures("corpus")
async def test_embedding_failure_falls_back_to_bm25(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient) -> None:
    res = await _retriever(pg_pool, qdrant, embedder=BrokenEmbedder()).retrieve(QUERY)
    assert res.degraded
    assert res.mode == "bm25_rerank"
    assert res.degradation_reasons == ["dense_unavailable:RuntimeError"]
    assert res.candidates[0].doc_id == "nw-kyc-policy"
    assert all(c.dense_rank is None for c in res.candidates)


@pytest.mark.usefixtures("corpus")
async def test_reranker_failure_keeps_rrf_order(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient) -> None:
    res = await _retriever(pg_pool, qdrant, reranker=OverlapReranker(fail=True)).retrieve(QUERY)
    assert res.degraded
    assert res.mode == "hybrid"
    scores = [c.rrf_score for c in res.candidates]
    assert scores == sorted(scores, reverse=True)


async def test_qdrant_down_raises_dependency_unavailable(pg_pool: asyncpg.Pool) -> None:
    dead = AsyncQdrantClient(url="http://127.0.0.1:1", timeout=1, check_compatibility=False)
    try:
        with pytest.raises(DependencyUnavailableError) as exc:
            await _retriever(pg_pool, dead).retrieve(QUERY)
        assert exc.value.status_code == 503
        assert "Qdrant" in exc.value.public_message
    finally:
        await dead.close()


@pytest.mark.usefixtures("corpus")
async def test_model_mismatch_fails_loudly_at_query_time(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient) -> None:
    other = HashingEmbedder(model_id="BAAI/bge-small-en-v1.5@deadbeef")
    with pytest.raises(EmbeddingModelMismatchError):
        await _retriever(pg_pool, qdrant, embedder=other).retrieve(QUERY)


@pytest.mark.skipif(not REDIS_URL, reason="REGWATCH_TEST_REDIS_URL not set")
@pytest.mark.usefixtures("corpus")
async def test_results_cached_in_redis_and_invalidated_by_index_version(
    pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient, tmp_path: Path
) -> None:
    redis = Redis.from_url(REDIS_URL)
    await redis.flushdb()
    try:
        r = _retriever(pg_pool, qdrant, cache=Cache(redis, 1))
        first = await r.retrieve(QUERY)
        assert len(await redis.keys("rw:retr:*")) == 1
        assert len(await redis.keys("rw:qemb:*")) == 1

        calls = {"n": 0}
        original = qdrant.query_points

        async def counting(*a: object, **k: object):
            calls["n"] += 1
            return await original(*a, **k)

        qdrant.query_points = counting  # type: ignore[method-assign]
        second = await r.retrieve(QUERY)
        assert calls["n"] == 0  # served from cache
        assert [c.chunk_id for c in second.candidates] == [c.chunk_id for c in first.candidates]

        # Re-ingesting a changed document bumps the index version -> new cache key.
        src = tmp_path / "p.md"
        shutil.copy(DATA / "policies" / "nw-kyc-policy.md", src)
        src.write_text(src.read_text().replace("once every five years", "once every two years"))
        s = _settings()
        ing = Ingestor(
            IndexStore(pg_pool, qdrant, s.qdrant_collection),
            HashingEmbedder(),
            BM25Encoder(s.bm25_k1, s.bm25_b, s.bm25_avg_doc_len),
            s,
        )
        await ing.ingest_paths([src], "policy")
        third = await r.retrieve(QUERY)
        assert calls["n"] > 0
        assert "once every two years" in third.candidates[0].text
    finally:
        await redis.flushdb()
        await redis.aclose()
