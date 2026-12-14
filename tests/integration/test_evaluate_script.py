"""Smoke test of scripts/evaluate.py code paths with test doubles. Proves the script runs
end to end; the numbers it produces here are meaningless and are not reported anywhere."""

from pathlib import Path

import asyncpg
import pytest
from qdrant_client import AsyncQdrantClient

from core.cache import Cache
from core.config import Settings
from ingestion.pipeline import Ingestor
from ingestion.store import IndexStore, ensure_collection
from llm.client import LLMClient
from llm.resilience import CircuitBreaker
from retrieval.bm25 import BM25Encoder
from retrieval.evaluation import evaluate_retrieval, load_golden
from retrieval.retriever import HybridRetriever, Mode
from scripts.evaluate import GOLDEN, generation_eval, render_markdown, threshold_report
from tests.conftest import needs_pg
from tests.fakes import HashingEmbedder, OverlapReranker, ScriptedLLM

pytestmark = [pytest.mark.integration, needs_pg]
DATA = Path(__file__).resolve().parents[2] / "data"


async def test_evaluate_script_runs_end_to_end(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient) -> None:
    s = Settings(
        _env_file=None,
        environment="test",
        qdrant_collection="test_chunks",
        rerank_threshold=0.5,
        company_profile_path=str(DATA / "company_profile.md"),
    )
    await ensure_collection(qdrant, s.qdrant_collection, 384)
    await Ingestor(
        IndexStore(pg_pool, qdrant, s.qdrant_collection),
        HashingEmbedder(),
        BM25Encoder(s.bm25_k1, s.bm25_b, s.bm25_avg_doc_len),
        s,
    ).ingest_paths([DATA / "policies"], "policy")
    retriever = HybridRetriever(
        qdrant=qdrant,
        pool=pg_pool,
        settings=s,
        bm25=BM25Encoder(s.bm25_k1, s.bm25_b, s.bm25_avg_doc_len),
        embedder=HashingEmbedder(),
        reranker=OverlapReranker(),
        cache=Cache(None, 1),
    )
    items = load_golden(GOLDEN)
    assert len(items) == 57
    assert sum(1 for i in items if not i.expected) == 3

    retrieval = [await evaluate_retrieval(retriever, items, m, k=5) for m in Mode]
    assert all(r["n"] == 54 and 0 <= r["recall@5"] <= 1 for r in retrieval)
    threshold = await threshold_report(retriever, items, 0.5)
    llm = LLMClient([(ScriptedLLM(), CircuitBreaker("s", 5, 60))], s, Cache(None, 1))  # type: ignore[list-item]
    gen = await generation_eval(retriever, llm, llm, pg_pool, s, items[:6] + items[-2:])
    assert gen["n"] == 8
    assert gen["citation_pass_rate_final"] is not None
    assert {"gap_detection_recall", "gap_detection_precision", "gaps_reported_compliant"} <= gen.keys()
    md = render_markdown(
        {"date": "x", "config": {"k": 1}, "retrieval": retrieval, "threshold": threshold, "generation": gen}
    )
    assert "| hybrid_rerank |" in md
    assert "Gap-classification accuracy" in md
