import json

import asyncpg
import structlog


async def audit(pool: asyncpg.Pool, actor: str, action: str, target: str | None, summary: dict) -> None:
    request_id = structlog.contextvars.get_contextvars().get("request_id")
    await pool.execute(
        "INSERT INTO audit_log (actor, action, target, summary, request_id) VALUES ($1, $2, $3, $4::jsonb, $5)",
        actor,
        action,
        target,
        json.dumps(summary, default=str),
        request_id,
    )
