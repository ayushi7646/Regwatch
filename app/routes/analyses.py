import asyncio
import json
import uuid
from collections.abc import AsyncIterator

import structlog
from fastapi import APIRouter, Depends, Header, Query, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.security import rate_limited
from core.audit import audit
from core.errors import DependencyUnavailableError, InvalidInputError, NotFoundError

router = APIRouter(tags=["analyses"])
TERMINAL = {"completed", "completed_with_warnings", "partial", "no_affected_policy", "failed"}


class AnalysisRequest(BaseModel):
    bulletin_id: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9._:\-]+$")


class AnalysisAccepted(BaseModel):
    run_id: str
    status: str
    result_url: str
    stream_url: str


def _runner(request: Request):
    services = request.app.state.services
    if services.runner is None:
        raise DependencyUnavailableError(
            "LLM", "no LLM provider configured (set REGWATCH_GEMINI_API_KEY / REGWATCH_GROQ_API_KEY)"
        )
    return services.runner


@router.post("/analyses", status_code=status.HTTP_202_ACCEPTED, response_model=AnalysisAccepted)
async def start_analysis(body: AnalysisRequest, request: Request, kid: str = Depends(rate_limited)) -> AnalysisAccepted:
    services = request.app.state.services
    await services.ensure_ready()
    runner = _runner(request)
    pool = services.resources.pg_pool
    doc = await pool.fetchrow("SELECT doc_id, doc_type, title FROM documents WHERE doc_id = $1", body.bulletin_id)
    if doc is None:
        raise NotFoundError(f"Bulletin '{body.bulletin_id}'")
    if doc["doc_type"] != "bulletin":
        raise InvalidInputError(f"'{body.bulletin_id}' is a {doc['doc_type']}, not a bulletin")
    run_id = uuid.uuid4().hex
    request_id = structlog.contextvars.get_contextvars().get("request_id", "")
    await pool.execute(
        """INSERT INTO analysis_runs (run_id, bulletin_id, requested_by, request_id, status)
           VALUES ($1, $2, $3, $4, 'queued')""",
        run_id,
        body.bulletin_id,
        kid,
        request_id,
    )
    await audit(pool, kid, "analysis_requested", run_id, {"bulletin_id": body.bulletin_id})
    runner.start(run_id, doc["doc_id"], doc["title"], request_id, kid)
    return AnalysisAccepted(
        run_id=run_id,
        status="queued",
        result_url=f"/analyses/{run_id}",
        stream_url=f"/analyses/{run_id}/stream",
    )


@router.get("/analyses")
async def list_analyses(
    request: Request, limit: int = Query(20, ge=1, le=100), _kid: str = Depends(rate_limited)
) -> list[dict]:
    rows = await request.app.state.services.resources.pg_pool.fetch(
        """SELECT r.run_id, r.bulletin_id, d.title AS bulletin_title, r.status, r.created_at, r.finished_at,
                  r.result->'summary' AS summary
           FROM analysis_runs r JOIN documents d ON d.doc_id = r.bulletin_id
           ORDER BY r.created_at DESC LIMIT $1""",
        limit,
    )
    return [{**dict(r), "summary": json.loads(r["summary"]) if r["summary"] else None} for r in rows]


async def _get_run(request: Request, run_id: str) -> dict:
    row = await request.app.state.services.resources.pg_pool.fetchrow(
        "SELECT * FROM analysis_runs WHERE run_id = $1", run_id
    )
    if row is None:
        raise NotFoundError(f"Analysis run '{run_id}'")
    return dict(row)


@router.get("/analyses/{run_id}")
async def get_analysis(run_id: str, request: Request, _kid: str = Depends(rate_limited)) -> dict:
    row = await _get_run(request, run_id)
    return {
        "run_id": row["run_id"],
        "bulletin_id": row["bulletin_id"],
        "status": row["status"],
        "requested_by": row["requested_by"],
        "created_at": row["created_at"],
        "finished_at": row["finished_at"],
        "result": json.loads(row["result"]) if row["result"] else None,
        "metrics": json.loads(row["metrics"]),
        "errors": json.loads(row["errors"]),
    }


@router.post("/analyses/{run_id}/resume", status_code=status.HTTP_202_ACCEPTED)
async def resume_analysis(run_id: str, request: Request, kid: str = Depends(rate_limited)) -> dict:
    await request.app.state.services.ensure_ready()
    runner = _runner(request)
    row = await _get_run(request, run_id)
    if runner.is_active(run_id):
        raise InvalidInputError("Run is already in progress", 409)
    if row["status"] in {"completed", "completed_with_warnings", "no_affected_policy"}:
        raise InvalidInputError(f"Run already finished with status '{row['status']}'", 409)
    request_id = structlog.contextvars.get_contextvars().get("request_id", "")
    await audit(request.app.state.services.resources.pg_pool, kid, "analysis_resumed", run_id, {})
    runner.resume(run_id, kid, request_id)
    return {"run_id": run_id, "status": "resuming"}


@router.get("/analyses/{run_id}/checkpoint")
async def inspect_checkpoint(run_id: str, request: Request, _kid: str = Depends(rate_limited)) -> dict:
    await request.app.state.services.ensure_ready()
    await _get_run(request, run_id)
    view = await _runner(request).checkpoint_view(run_id)
    if view is None:
        raise NotFoundError(f"Checkpoint for run '{run_id}'")
    return view


@router.get("/analyses/{run_id}/events")
async def list_events(
    run_id: str,
    request: Request,
    _kid: str = Depends(rate_limited),
    after: int = Query(0, ge=0),
) -> dict:
    """Polling alternative to /stream, for clients behind proxies that buffer or drop SSE."""
    await _get_run(request, run_id)
    rows = await request.app.state.services.resources.pg_pool.fetch(
        "SELECT id, stage, status, detail, created_at FROM run_events WHERE run_id=$1 AND id>$2 ORDER BY id LIMIT 200",
        run_id,
        after,
    )
    events = [
        {
            "id": r["id"],
            "stage": r["stage"],
            "status": r["status"],
            "detail": json.loads(r["detail"]),
            "at": r["created_at"].isoformat(),
        }
        for r in rows
    ]
    finished = any(e["stage"] == "run" and e["status"] in TERMINAL for e in events)
    return {"run_id": run_id, "events": events, "finished": finished}


@router.get("/analyses/{run_id}/stream")
async def stream_analysis(
    run_id: str,
    request: Request,
    _kid: str = Depends(rate_limited),
    last_event_id: str | None = Header(None, alias="Last-Event-ID"),
) -> StreamingResponse:
    """Server-Sent Events: one event per agent start/finish. Events are read from Postgres,
    so any replica can serve the stream and a reconnecting client resumes via Last-Event-ID."""
    services = request.app.state.services
    await _get_run(request, run_id)
    pool = services.resources.pg_pool
    poll = services.settings.sse_poll_interval_s
    start_after = int(last_event_id) if last_event_id and last_event_id.isdigit() else 0

    async def events() -> AsyncIterator[str]:
        last_id, idle = start_after, 0.0
        yield "retry: 3000\n\n"
        while True:
            if await request.is_disconnected():
                return
            rows = await pool.fetch(
                "SELECT id, stage, status, detail, created_at FROM run_events WHERE run_id=$1 AND id>$2 ORDER BY id",
                run_id,
                last_id,
            )
            for r in rows:
                last_id = r["id"]
                payload = {
                    "stage": r["stage"],
                    "status": r["status"],
                    "detail": json.loads(r["detail"]),
                    "at": r["created_at"].isoformat(),
                }
                yield f"id: {r['id']}\nevent: progress\ndata: {json.dumps(payload)}\n\n"
                if r["stage"] == "run" and r["status"] in TERMINAL:
                    yield "event: end\ndata: {}\n\n"
                    return
            idle = 0.0 if rows else idle + poll
            if idle >= 15:
                yield ": keep-alive\n\n"
                idle = 0.0
            await asyncio.sleep(poll)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
