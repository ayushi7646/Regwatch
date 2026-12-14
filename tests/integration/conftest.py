"""Pipeline environment for integration tests: real Postgres (state checkpoints, runs, events,
audit) and Qdrant's engine, with test-double models (hashing embedder, overlap reranker,
scripted LLM)."""

import json
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import asyncpg
import pytest
from qdrant_client import AsyncQdrantClient

from agents.checkpoint import Checkpointer
from agents.deps import AgentDeps
from agents.events import PgEventSink
from agents.graph import build_graph
from agents.runner import AnalysisRunner
from core.cache import Cache
from core.config import Settings
from ingestion.pipeline import Ingestor
from ingestion.store import IndexStore, ensure_collection
from llm.client import LLMClient
from llm.resilience import CircuitBreaker
from retrieval.bm25 import BM25Encoder
from retrieval.retriever import HybridRetriever
from tests.fakes import HashingEmbedder, OverlapReranker, ScriptedLLM

DATA = Path(__file__).resolve().parents[2] / "data"

KYC_BULLETIN = """---
doc_id: test-kyc-bulletin
title: Test KYC Directions
---
# Test KYC Directions

## 3. Periodic Updation

3.1 Regulated entities shall carry out periodic updation of KYC at least once every two years for high risk customers.
"""

OFF_TOPIC_BULLETIN = """---
doc_id: test-offtopic
title: Test Stadium Circular
---
# Stadium Circular

## 1. Seating

1.1 Stadium operators shall provide cricket seating capacity charts at every gate.
"""


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        qdrant_collection="test_chunks",
        rerank_threshold=0.5,
        llm_max_retries=1,
        llm_backoff_base_s=0.001,
        llm_backoff_max_s=0.001,
    )


class Env:
    def __init__(self, pool: asyncpg.Pool, qdrant: AsyncQdrantClient, ckpt: Checkpointer) -> None:
        self.pool, self.qdrant, self.ckpt = pool, qdrant, ckpt
        self.s = _settings()

    async def ingest(self, tmp: Path, name: str, text: str, doc_type: str) -> None:
        f = tmp / name
        f.write_text(text)
        ing = Ingestor(
            IndexStore(self.pool, self.qdrant, self.s.qdrant_collection),
            HashingEmbedder(),
            BM25Encoder(self.s.bm25_k1, self.s.bm25_b, self.s.bm25_avg_doc_len),
            self.s,
        )
        report = await ing.ingest_paths([f], doc_type)  # type: ignore[arg-type]
        assert not report.failed, report.failed
        assert not report.duplicates, report.duplicates

    def runner(self, llm: ScriptedLLM, retriever: HybridRetriever | None = None) -> AnalysisRunner:
        retriever = retriever or HybridRetriever(
            qdrant=self.qdrant,
            pool=self.pool,
            settings=self.s,
            bm25=BM25Encoder(self.s.bm25_k1, self.s.bm25_b, self.s.bm25_avg_doc_len),
            embedder=HashingEmbedder(),
            reranker=OverlapReranker(),
            cache=Cache(None, 1),
        )
        client = LLMClient([(llm, CircuitBreaker("scripted", 5, 60))], self.s, Cache(None, 1))  # type: ignore[list-item]
        events = PgEventSink(self.pool)
        deps = AgentDeps(self.pool, retriever, client, events, self.s, "NBFC-ICC, Middle Layer.")
        return AnalysisRunner(build_graph(deps, self.ckpt.saver), self.pool, events, deps.company_profile)

    async def run(self, runner: AnalysisRunner, bulletin_id: str) -> dict:
        run_id = uuid.uuid4().hex
        await self.pool.execute(
            "INSERT INTO analysis_runs (run_id, bulletin_id, requested_by, status) VALUES ($1,$2,'test','queued')",
            run_id,
            bulletin_id,
        )
        runner.start(run_id, bulletin_id, "Test bulletin", "req-1", "test")
        await runner._tasks[run_id]
        row = await self.pool.fetchrow("SELECT * FROM analysis_runs WHERE run_id=$1", run_id)
        return {**dict(row), "result": json.loads(row["result"]), "metrics": json.loads(row["metrics"])}


@pytest.fixture
async def env(pg_pool: asyncpg.Pool, pg_dsn: str, qdrant: AsyncQdrantClient, tmp_path: Path) -> AsyncIterator[Env]:
    s = _settings()
    await ensure_collection(qdrant, s.qdrant_collection, 384)
    ckpt = Checkpointer(pg_dsn, max_size=4, timeout_s=5)
    await ckpt.open()
    await ckpt.ensure_ready()
    e = Env(pg_pool, qdrant, ckpt)
    ing = Ingestor(
        IndexStore(pg_pool, qdrant, s.qdrant_collection),
        HashingEmbedder(),
        BM25Encoder(s.bm25_k1, s.bm25_b, s.bm25_avg_doc_len),
        s,
    )
    await ing.ingest_paths([DATA / "policies"], "policy")
    await e.ingest(tmp_path, "kyc.md", KYC_BULLETIN, "bulletin")
    await e.ingest(tmp_path, "off.md", OFF_TOPIC_BULLETIN, "bulletin")
    yield e
    await ckpt.close()
