"""Ingestion orchestration: parse -> clean -> chunk -> dedupe -> embed -> index.

One file failing (corrupt PDF, scanned image, bad encoding) is logged and skipped; the
job continues and the report lists every failure.
"""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

import structlog

from core.config import Settings
from core.injection import detect_injection
from ingestion.chunker import chunk_document, content_hash
from ingestion.embedding import Embedder, embed_in_batches
from ingestion.models import DocType, ParsedDocument
from ingestion.parsers import SUPPORTED_SUFFIXES, load_manifest, parse_file
from ingestion.store import IndexStore
from retrieval.bm25 import BM25Encoder

log = structlog.get_logger("ingestion")


@dataclass
class IngestReport:
    ingested: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    duplicates: list[tuple[str, str]] = field(default_factory=list)  # (path, existing doc_id)
    failed: list[tuple[str, str]] = field(default_factory=list)  # (path, reason)
    chunks_written: int = 0
    injection_flagged: list[str] = field(default_factory=list)


@dataclass
class Ingestor:
    store: IndexStore
    embedder: Embedder
    bm25: BM25Encoder
    settings: Settings

    async def ingest_document(self, doc: ParsedDocument, report: IngestReport) -> None:
        full_text, chunks = chunk_document(
            doc, self.embedder.count_tokens, self.settings.chunk_max_tokens, self.settings.chunk_overlap_ratio
        )
        doc_hash = content_hash(full_text)
        previous = await self.store.existing_hash(doc.doc_id)
        if previous == doc_hash:
            report.unchanged.append(doc.doc_id)
            log.info("document_unchanged", doc_id=doc.doc_id)
            return
        twin = await self.store.doc_with_hash(doc_hash)
        if twin is not None and twin != doc.doc_id:
            report.duplicates.append((doc.source_path, twin))
            log.info("document_duplicate_skipped", doc_id=doc.doc_id, duplicate_of=twin)
            return

        texts = [c.embedded_text for c in chunks]
        dense = await asyncio.to_thread(
            embed_in_batches,
            self.embedder,
            texts,
            self.settings.embedding_batch_size,
            self.settings.embedding_max_retries,
        )
        sparse = [self.bm25.encode_document(t) for t in texts]
        flags = [[f.as_dict() for f in detect_injection(c.text)] for c in chunks]
        if any(flags):
            report.injection_flagged.append(doc.doc_id)
            log.warning(
                "injection_suspected_in_document",
                doc_id=doc.doc_id,
                rules=sorted({f["rule"] for fl in flags for f in fl}),
            )
        version = await self.store.replace_document(
            doc, full_text, doc_hash, chunks, dense, sparse, self.embedder.model_id, flags
        )
        report.ingested.append(doc.doc_id)
        report.chunks_written += len(chunks)
        log.info(
            "document_ingested",
            doc_id=doc.doc_id,
            chunks=len(chunks),
            replaced=previous is not None,
            index_version=version,
        )

    async def ingest_paths(self, paths: list[Path], doc_type: DocType) -> IngestReport:
        report = IngestReport()
        files: list[Path] = []
        for p in paths:
            files.extend(sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p])
        for path in files:
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            try:
                doc = parse_file(path, doc_type, load_manifest(path.parent))
                await self.ingest_document(doc, report)
            except Exception as exc:  # per-file isolation: log, record, continue
                log.error("ingestion_failed", path=str(path), error_type=type(exc).__name__, error=str(exc)[:300])
                report.failed.append((str(path), f"{type(exc).__name__}: {exc}"[:300]))
        return report
