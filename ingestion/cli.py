"""Batch ingestion job.

    python -m ingestion.cli --path data/policies --doc-type policy
    python -m ingestion.cli --path data/bulletins --doc-type bulletin

Exit code 0: all files ok. 2: finished, but some files failed (see summary).
"""

import argparse
import asyncio
import sys
from pathlib import Path

import asyncpg
from qdrant_client import AsyncQdrantClient

from core.config import get_settings
from core.db import apply_schema
from core.logging import configure_logging
from ingestion.embedding import SentenceTransformerEmbedder
from ingestion.pipeline import Ingestor, IngestReport
from ingestion.store import IndexStore, check_embedding_model, ensure_collection
from retrieval.bm25 import BM25Encoder


def print_summary(report: IngestReport) -> None:
    print("\n=== Ingestion summary ===")
    print(f"ingested:   {len(report.ingested)} documents, {report.chunks_written} chunks")
    print(f"unchanged:  {len(report.unchanged)}")
    print(f"duplicates: {len(report.duplicates)}")
    for path, twin in report.duplicates:
        print(f"  - {path} (same content as {twin})")
    print(f"failed:     {len(report.failed)}")
    for path, reason in report.failed:
        print(f"  - {path}: {reason}")
    if report.injection_flagged:
        print(f"WARNING suspected prompt injection in: {', '.join(report.injection_flagged)}")


async def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest policy or bulletin documents")
    parser.add_argument("--path", type=Path, nargs="+", required=True)
    parser.add_argument("--doc-type", choices=["policy", "bulletin"], required=True)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    pool = await asyncpg.create_pool(settings.postgres_dsn.get_secret_value(), timeout=settings.postgres_timeout_s)
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    qdrant = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=api_key,
        timeout=int(settings.qdrant_timeout_s),
        check_compatibility=False,
    )
    try:
        await apply_schema(pool)
        await ensure_collection(qdrant, settings.qdrant_collection, settings.embedding_dim)
        embedder = await asyncio.to_thread(
            SentenceTransformerEmbedder,
            settings.embedding_model,
            settings.model_device,
            settings.embedding_query_prefix,
        )
        await check_embedding_model(pool, embedder.model_id)
        ingestor = Ingestor(
            store=IndexStore(pool, qdrant, settings.qdrant_collection),
            embedder=embedder,
            bm25=BM25Encoder(settings.bm25_k1, settings.bm25_b, settings.bm25_avg_doc_len),
            settings=settings,
        )
        report = await ingestor.ingest_paths(args.path, args.doc_type)
    finally:
        await pool.close()
        await qdrant.close()
    print_summary(report)
    return 2 if report.failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
