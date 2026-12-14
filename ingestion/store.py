"""Writes documents and chunks to Postgres (system of record) and Qdrant (search index).

Write order for a (re)ingested document: Qdrant first (delete old points, upsert new),
then one Postgres transaction (replace document + chunks, bump index version). Postgres
is the commit record: if Qdrant fails, Postgres still holds the old hash, so the next run
redoes the document; if Postgres fails after Qdrant succeeded, the same happens. Either
way a re-run converges, which is what makes re-ingestion idempotent.
"""

import json
import uuid

import asyncpg
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from core.db import bump_index_version, get_meta
from core.errors import EmbeddingModelMismatchError
from ingestion.models import Chunk, ParsedDocument

DENSE = "dense"
SPARSE = "bm25"
_POINT_NS = uuid.UUID("5b0c6c1e-4a52-4f37-9d2c-1f1d0f3c7a11")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NS, chunk_id))


async def ensure_collection(qdrant: AsyncQdrantClient, name: str, dim: int) -> None:
    if await qdrant.collection_exists(name):
        return
    await qdrant.create_collection(
        name,
        vectors_config={DENSE: qm.VectorParams(size=dim, distance=qm.Distance.COSINE)},
        sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
    )
    for field_name, schema in (
        ("doc_id", qm.PayloadSchemaType.KEYWORD),
        ("doc_type", qm.PayloadSchemaType.KEYWORD),
        ("effective_date", qm.PayloadSchemaType.DATETIME),
    ):
        await qdrant.create_payload_index(name, field_name=field_name, field_schema=schema)


async def check_embedding_model(pool: asyncpg.Pool, model_id: str) -> None:
    """Fail loudly if the index was built with another model (or model revision)."""
    stored = await get_meta(pool, "embedding_model")
    if stored is not None and stored != model_id:
        raise EmbeddingModelMismatchError(indexed=stored, configured=model_id)


class IndexStore:
    def __init__(self, pool: asyncpg.Pool, qdrant: AsyncQdrantClient, collection: str) -> None:
        self.pool = pool
        self.qdrant = qdrant
        self.collection = collection

    async def existing_hash(self, doc_id: str) -> str | None:
        return await self.pool.fetchval("SELECT content_hash FROM documents WHERE doc_id = $1", doc_id)

    async def doc_with_hash(self, content_hash: str) -> str | None:
        return await self.pool.fetchval("SELECT doc_id FROM documents WHERE content_hash = $1", content_hash)

    async def replace_document(
        self,
        doc: ParsedDocument,
        full_text: str,
        doc_hash: str,
        chunks: list[Chunk],
        dense: list[list[float]],
        sparse: list[tuple[list[int], list[float]]],
        model_id: str,
        injection_flags: list[list[dict[str, str]]],
    ) -> int:
        eff = doc.effective_date.isoformat() if doc.effective_date else None
        await self.qdrant.delete(
            self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc.doc_id))])
            ),
            wait=True,
        )
        points = [
            qm.PointStruct(
                id=point_id(c.chunk_id),
                vector={DENSE: d, SPARSE: qm.SparseVector(indices=s[0], values=s[1])},
                payload={
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "doc_type": c.doc_type,
                    "title": doc.title,
                    "section": c.section,
                    "clause": c.clause,
                    "page": c.page,
                    "text": c.text,
                    "char_start": c.char_start,
                    "char_end": c.char_end,
                    "content_hash": c.content_hash,
                    "effective_date": f"{eff}T00:00:00Z" if eff else None,
                    "embedding_model": model_id,
                },
            )
            for c, d, s in zip(chunks, dense, sparse, strict=True)
        ]
        if points:
            await self.qdrant.upsert(self.collection, points=points, wait=True)

        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute("DELETE FROM documents WHERE doc_id = $1", doc.doc_id)  # cascades to chunks
            await conn.execute(
                """INSERT INTO documents
                       (doc_id, doc_type, title, source_path, content_hash, effective_date, metadata, full_text)
                   VALUES ($1,$2,$3,$4,$5,$6,$7::jsonb,$8)""",
                doc.doc_id,
                doc.doc_type,
                doc.title,
                doc.source_path,
                doc_hash,
                doc.effective_date,
                json.dumps(doc.metadata),
                full_text,
            )
            await conn.executemany(
                """INSERT INTO chunks (chunk_id, doc_id, doc_type, seq, text, embedded_text, section, clause, page,
                       char_start, char_end, content_hash, token_count, embedding_model, injection_flags)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15::jsonb)""",
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.doc_type,
                        c.seq,
                        c.text,
                        c.embedded_text,
                        c.section,
                        c.clause,
                        c.page,
                        c.char_start,
                        c.char_end,
                        c.content_hash,
                        c.token_count,
                        model_id,
                        json.dumps(f),
                    )
                    for c, f in zip(chunks, injection_flags, strict=True)
                ],
            )
            await conn.execute(
                """INSERT INTO index_meta (key, value) VALUES ('embedding_model', $1)
                   ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value""",
                model_id,
            )
            return await bump_index_version(conn)
