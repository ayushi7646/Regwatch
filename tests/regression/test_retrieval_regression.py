"""Golden-set retrieval must not regress.

1. test_bm25_ci_regression (runs in CI, deterministic): BM25-only retrieval over the real
   policy corpus with word-count chunking. Guards the chunker, BM25 encoder, RRF plumbing and
   Qdrant query code against regressions. Its numbers are a CI fixture, NOT a quality metric
   (production chunks with the embedding model's tokenizer). Refresh deliberately with
   REGWATCH_UPDATE_CI_BASELINE=1.
2. test_real_model_regression (opt-in, -m eval): hybrid + rerank with the real models against
   eval/baseline.json written by `python -m scripts.evaluate --write-baseline`.
"""

import json
import os
from pathlib import Path

import asyncpg
import pytest
from qdrant_client import AsyncQdrantClient

from core.cache import Cache
from core.config import Settings, get_settings
from ingestion.pipeline import Ingestor
from ingestion.store import IndexStore, ensure_collection
from retrieval.bm25 import BM25Encoder
from retrieval.evaluation import evaluate_retrieval, load_golden
from retrieval.retriever import HybridRetriever, Mode
from tests.conftest import needs_pg
from tests.fakes import HashingEmbedder

ROOT = Path(__file__).resolve().parents[2]
CI_BASELINE = ROOT / "eval" / "baseline_ci.json"
REAL_BASELINE = ROOT / "eval" / "baseline.json"
TOLERANCE = 0.02


@pytest.mark.integration
@needs_pg
async def test_bm25_ci_regression(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient) -> None:
    s = Settings(_env_file=None, environment="test", qdrant_collection="ci_chunks")
    await ensure_collection(qdrant, s.qdrant_collection, 384)
    bm25 = BM25Encoder(s.bm25_k1, s.bm25_b, s.bm25_avg_doc_len)
    await Ingestor(IndexStore(pg_pool, qdrant, s.qdrant_collection), HashingEmbedder(), bm25, s).ingest_paths(
        [ROOT / "data" / "policies"], "policy"
    )
    retriever = HybridRetriever(
        qdrant=qdrant, pool=pg_pool, settings=s, bm25=bm25, embedder=None, reranker=None, cache=Cache(None, 1)
    )
    r = await evaluate_retrieval(retriever, load_golden(ROOT / "eval" / "golden_set.json"), Mode.BM25, k=5)
    current = {"recall@5": r["recall@5"], "mrr": r["mrr"]}
    if os.getenv("REGWATCH_UPDATE_CI_BASELINE") == "1":
        CI_BASELINE.write_text(json.dumps({"bm25_word_chunking": current}, indent=2) + "\n")
    baseline = json.loads(CI_BASELINE.read_text())["bm25_word_chunking"]
    assert current["recall@5"] >= baseline["recall@5"] - TOLERANCE, (current, baseline)
    assert current["mrr"] >= baseline["mrr"] - TOLERANCE, (current, baseline)


@pytest.mark.eval
@pytest.mark.skipif(not REAL_BASELINE.exists(), reason="run `python -m scripts.evaluate --write-baseline` first")
async def test_real_model_regression() -> None:
    from ingestion.embedding import SentenceTransformerEmbedder
    from retrieval.reranker import CrossEncoderReranker

    s = get_settings()
    pool = await asyncpg.create_pool(s.postgres_dsn.get_secret_value())
    client = AsyncQdrantClient(
        url=s.qdrant_url,
        api_key=s.qdrant_api_key.get_secret_value() if s.qdrant_api_key else None,
        check_compatibility=False,
    )
    try:
        retriever = HybridRetriever(
            qdrant=client,
            pool=pool,
            settings=s,
            bm25=BM25Encoder(s.bm25_k1, s.bm25_b, s.bm25_avg_doc_len),
            embedder=SentenceTransformerEmbedder(s.embedding_model, s.model_device, s.embedding_query_prefix),
            reranker=CrossEncoderReranker(s.reranker_model, s.model_device),
            cache=Cache(None, 1),
        )
        r = await evaluate_retrieval(retriever, load_golden(ROOT / "eval" / "golden_set.json"), Mode.HYBRID_RERANK, k=5)
    finally:
        await pool.close()
        await client.close()
    baseline = json.loads(REAL_BASELINE.read_text())["hybrid_rerank"]
    assert r["recall@5"] >= baseline["recall@5"] - TOLERANCE
    assert r["mrr"] >= baseline["mrr"] - TOLERANCE
