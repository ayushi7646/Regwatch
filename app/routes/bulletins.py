import tempfile
from datetime import date
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status
from pydantic import BaseModel

from app.security import rate_limited
from core.audit import audit
from core.errors import InvalidInputError
from ingestion.chunker import build_full_text
from ingestion.parsers import ParseError, parse_file, slugify
from ingestion.pipeline import IngestReport

router = APIRouter(tags=["bulletins"])
ALLOWED = {".pdf", ".md", ".txt"}


class BulletinIngested(BaseModel):
    doc_id: str
    title: str
    status: str  # ingested | unchanged | duplicate
    duplicate_of: str | None = None
    chunks: int
    injection_suspected: bool


@router.post("/bulletins", status_code=status.HTTP_201_CREATED, response_model=BulletinIngested)
async def upload_bulletin(
    request: Request,
    file: UploadFile = File(...),
    title: str | None = Form(None, max_length=300),
    effective_date: date | None = Form(None),
    kid: str = Depends(rate_limited),
) -> BulletinIngested:
    services = request.app.state.services
    s = services.settings
    name = Path(file.filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED:
        raise InvalidInputError(f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED)}", 415)
    data = await file.read()
    if not data.strip():
        raise InvalidInputError("Uploaded bulletin is empty")

    await services.ensure_ready()
    ingestor = services.ingestor()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_bytes(data)
        manifest = {
            name: {
                "doc_id": f"upload-{slugify(Path(name).stem)}",
                "title": title or Path(name).stem,
                **({"effective_date": effective_date.isoformat()} if effective_date else {}),
            }
        }
        try:
            doc = parse_file(path, "bulletin", manifest)
        except ParseError as exc:
            raise InvalidInputError(str(exc)) from exc
        if suffix != ".pdf":  # text uploads: front matter is not trusted for identity
            doc.doc_id, doc.title = manifest[name]["doc_id"], manifest[name]["title"]
            doc.effective_date = effective_date
        text_len = len(build_full_text(doc)[0])
        if text_len < s.min_bulletin_chars:
            raise InvalidInputError(f"Bulletin has too little text ({text_len} chars, minimum {s.min_bulletin_chars})")
        if text_len > s.max_bulletin_chars:
            raise InvalidInputError(f"Bulletin text too long ({text_len} chars, maximum {s.max_bulletin_chars})", 413)

        report = IngestReport()
        await ingestor.ingest_document(doc, report)

    if report.duplicates:
        result = BulletinIngested(
            doc_id=doc.doc_id,
            title=doc.title,
            status="duplicate",
            duplicate_of=report.duplicates[0][1],
            chunks=0,
            injection_suspected=False,
        )
    else:
        chunks = await services.resources.pg_pool.fetchval("SELECT count(*) FROM chunks WHERE doc_id=$1", doc.doc_id)
        result = BulletinIngested(
            doc_id=doc.doc_id,
            title=doc.title,
            status="ingested" if report.ingested else "unchanged",
            chunks=chunks,
            injection_suspected=doc.doc_id in report.injection_flagged,
        )
    await audit(services.resources.pg_pool, kid, "bulletin_uploaded", result.doc_id, result.model_dump())
    return result


@router.get("/bulletins")
async def list_bulletins(request: Request, _kid: str = Depends(rate_limited)) -> list[dict]:
    services = request.app.state.services
    await services.ensure_ready()
    rows = await services.resources.pg_pool.fetch(
        """SELECT d.doc_id, d.title, d.effective_date, d.metadata->>'regulator' AS regulator, d.ingested_at,
                  count(c.chunk_id) AS chunks
           FROM documents d LEFT JOIN chunks c USING (doc_id)
           WHERE d.doc_type = 'bulletin' GROUP BY d.doc_id ORDER BY d.ingested_at DESC"""
    )
    return [dict(r) for r in rows]
