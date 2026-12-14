from fastapi import APIRouter, Depends, Request

from app.security import rate_limited

router = APIRouter(tags=["policies"])


@router.get("/policies")
async def list_policies(request: Request, _kid: str = Depends(rate_limited)) -> list[dict]:
    services = request.app.state.services
    await services.ensure_ready()
    rows = await services.resources.pg_pool.fetch(
        """SELECT d.doc_id, d.title, d.effective_date, d.metadata->>'version' AS version, d.ingested_at,
                  count(c.chunk_id) AS chunks
           FROM documents d LEFT JOIN chunks c USING (doc_id)
           WHERE d.doc_type = 'policy' GROUP BY d.doc_id ORDER BY d.doc_id"""
    )
    return [dict(r) for r in rows]
