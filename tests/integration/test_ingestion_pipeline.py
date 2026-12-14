import shutil
from pathlib import Path

import asyncpg
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from core.config import Settings
from core.errors import EmbeddingModelMismatchError
from ingestion.pipeline import Ingestor
from ingestion.store import IndexStore, check_embedding_model, ensure_collection
from retrieval.bm25 import BM25Encoder
from tests.conftest import needs_pg
from tests.fakes import HashingEmbedder

pytestmark = [pytest.mark.integration, needs_pg]

POLICIES = Path(__file__).resolve().parents[2] / "data" / "policies"
COLLECTION = "test_chunks"


async def _ingestor(pool: asyncpg.Pool, qdrant: AsyncQdrantClient, embedder: HashingEmbedder | None = None) -> Ingestor:
    settings = Settings(_env_file=None, environment="test")
    await ensure_collection(qdrant, COLLECTION, 384)
    return Ingestor(
        store=IndexStore(pool, qdrant, COLLECTION),
        embedder=embedder or HashingEmbedder(),
        bm25=BM25Encoder(settings.bm25_k1, settings.bm25_b, settings.bm25_avg_doc_len),
        settings=settings,
    )


async def _qdrant_count(qdrant: AsyncQdrantClient, doc_id: str | None = None) -> int:
    flt = None
    if doc_id:
        flt = qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])
    return (await qdrant.count(COLLECTION, count_filter=flt, exact=True)).count


async def test_full_policy_corpus_ingests_consistently(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient) -> None:
    ing = await _ingestor(pg_pool, qdrant)
    report = await ing.ingest_paths([POLICIES], "policy")
    assert len(report.ingested) == 11
    assert not report.failed
    pg_chunks = await pg_pool.fetchval("SELECT count(*) FROM chunks")
    assert pg_chunks == report.chunks_written == await _qdrant_count(qdrant)
    row = await pg_pool.fetchrow("SELECT * FROM chunks WHERE doc_id = 'nw-kyc-policy' AND clause LIKE '6.1%'")
    assert row["embedding_model"] == "test/hashing-embedder@v1"
    assert row["section"] == "6. Periodic Updation of KYC"
    assert await pg_pool.fetchval("SELECT value FROM index_meta WHERE key='index_version'") == "11"


async def test_reingest_unchanged_is_a_noop(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient) -> None:
    emb = HashingEmbedder()
    ing = await _ingestor(pg_pool, qdrant, emb)
    await ing.ingest_paths([POLICIES], "policy")
    calls = emb.calls
    report = await ing.ingest_paths([POLICIES], "policy")
    assert len(report.unchanged) == 11
    assert not report.ingested
    assert emb.calls == calls  # nothing re-embedded


async def test_changed_document_replaces_old_chunks(
    pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient, tmp_path: Path
) -> None:
    src = tmp_path / "policies"
    shutil.copytree(POLICIES, src)
    ing = await _ingestor(pg_pool, qdrant)
    await ing.ingest_paths([src], "policy")
    before = await pg_pool.fetch("SELECT chunk_id FROM chunks WHERE doc_id = 'nw-infosec-policy'")

    p = src / "nw-infosec-policy.md"
    p.write_text(p.read_text().replace("within twenty-four hours of detection", "within six hours of detection"))
    report = await ing.ingest_paths([p], "policy")
    assert report.ingested == ["nw-infosec-policy"]

    after = await pg_pool.fetch("SELECT chunk_id, text FROM chunks WHERE doc_id = 'nw-infosec-policy'")
    assert {r["chunk_id"] for r in before} != {r["chunk_id"] for r in after}
    assert any("within six hours" in r["text"] for r in after)
    assert not any("twenty-four hours of detection" in r["text"] for r in after)
    assert await _qdrant_count(qdrant, "nw-infosec-policy") == len(after)  # no stale points left behind


async def test_duplicate_document_under_other_name_skipped(
    pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient, tmp_path: Path
) -> None:
    a = tmp_path / "a.md"
    a.write_text((POLICIES / "nw-kyc-policy.md").read_text())
    b = tmp_path / "b.md"
    b.write_text((POLICIES / "nw-kyc-policy.md").read_text().replace("doc_id: nw-kyc-policy", "doc_id: kyc-copy"))
    ing = await _ingestor(pg_pool, qdrant)
    report = await ing.ingest_paths([a, b], "policy")
    assert report.ingested == ["nw-kyc-policy"]
    assert report.duplicates == [(str(b), "nw-kyc-policy")]


async def test_corrupt_file_isolated_and_job_continues(
    pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient, tmp_path: Path
) -> None:
    shutil.copy(POLICIES / "nw-kyc-policy.md", tmp_path / "kyc.md")
    (tmp_path / "corrupt.pdf").write_bytes(b"%PDF-1.7\n\x00garbage")
    (tmp_path / "empty.md").write_text("---\ndoc_id: empty\n---\n# Title only\n")
    ing = await _ingestor(pg_pool, qdrant)
    report = await ing.ingest_paths([tmp_path], "policy")
    assert report.ingested == ["nw-kyc-policy"]
    assert {Path(p).name for p, _ in report.failed} == {"corrupt.pdf", "empty.md"}


async def test_embedding_retry_then_success(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient) -> None:
    class Flaky(HashingEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.failures = 1

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if self.failures:
                self.failures -= 1
                raise RuntimeError("transient")
            return super().embed_documents(texts)

    ing = await _ingestor(pg_pool, qdrant, Flaky())
    report = await ing.ingest_paths([POLICIES / "nw-kyc-policy.md"], "policy")
    assert report.ingested == ["nw-kyc-policy"]


async def test_embedding_model_mismatch_fails_loudly(pg_pool: asyncpg.Pool, qdrant: AsyncQdrantClient) -> None:
    ing = await _ingestor(pg_pool, qdrant)
    await ing.ingest_paths([POLICIES / "nw-kyc-policy.md"], "policy")
    await check_embedding_model(pg_pool, "test/hashing-embedder@v1")  # same model: fine
    with pytest.raises(EmbeddingModelMismatchError):
        await check_embedding_model(pg_pool, "BAAI/bge-small-en-v1.5@abc123")
