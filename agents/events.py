"""Run progress events, persisted to Postgres so the SSE endpoint works from any API
replica and survives a client reconnect (it resumes from the last event id it saw)."""

import json
from typing import Protocol

import asyncpg


class EventSink(Protocol):
    async def emit(self, run_id: str, stage: str, status: str, detail: dict | None = None) -> None: ...


class PgEventSink:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    async def emit(self, run_id: str, stage: str, status: str, detail: dict | None = None) -> None:
        await self.pool.execute(
            "INSERT INTO run_events (run_id, stage, status, detail) VALUES ($1, $2, $3, $4::jsonb)",
            run_id,
            stage,
            status,
            json.dumps(detail or {}, default=str),
        )
