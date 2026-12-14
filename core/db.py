"""Postgres schema. Applied idempotently at startup and by the ingestion CLI.

Plain SQL instead of Alembic: the schema is small and additive, and every statement
is IF NOT EXISTS, so applying it on every boot is safe. If the schema starts needing
destructive changes, that is the point to introduce a migration tool.
"""

import asyncpg

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    doc_type        TEXT NOT NULL CHECK (doc_type IN ('bulletin', 'policy')),
    title           TEXT NOT NULL,
    source_path     TEXT NOT NULL,
    content_hash    TEXT NOT NULL,
    effective_date  DATE,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    full_text       TEXT NOT NULL,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS documents_hash_idx ON documents (content_hash);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id         TEXT PRIMARY KEY,
    doc_id           TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    doc_type         TEXT NOT NULL,
    seq              INT NOT NULL,
    text             TEXT NOT NULL,
    embedded_text    TEXT NOT NULL,
    section          TEXT,
    clause           TEXT,
    page             INT,
    char_start       INT NOT NULL,
    char_end         INT NOT NULL,
    content_hash     TEXT NOT NULL,
    token_count      INT NOT NULL,
    embedding_model  TEXT NOT NULL,
    injection_flags  JSONB NOT NULL DEFAULT '[]'::jsonb,
    ingested_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id);

CREATE TABLE IF NOT EXISTS index_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analysis_runs (
    run_id          TEXT PRIMARY KEY,
    bulletin_id     TEXT NOT NULL REFERENCES documents(doc_id),
    requested_by    TEXT NOT NULL,
    request_id      TEXT,
    status          TEXT NOT NULL,
    result          JSONB,
    metrics         JSONB NOT NULL DEFAULT '{}'::jsonb,
    errors          JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS run_events (
    id          BIGSERIAL PRIMARY KEY,
    run_id      TEXT NOT NULL REFERENCES analysis_runs(run_id) ON DELETE CASCADE,
    stage       TEXT NOT NULL,
    status      TEXT NOT NULL,
    detail      JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS run_events_run_idx ON run_events (run_id, id);

CREATE TABLE IF NOT EXISTS audit_log (
    id          BIGSERIAL PRIMARY KEY,
    actor       TEXT NOT NULL,
    action      TEXT NOT NULL,
    target      TEXT,
    summary     JSONB NOT NULL DEFAULT '{}'::jsonb,
    request_id  TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


async def apply_schema(pool: asyncpg.Pool) -> None:
    # Serialise concurrent boots (several API replicas) on an advisory lock.
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(7243019)")
        await conn.execute(SCHEMA)


async def get_meta(pool: asyncpg.Pool, key: str) -> str | None:
    return await pool.fetchval("SELECT value FROM index_meta WHERE key = $1", key)


async def bump_index_version(conn: asyncpg.Connection) -> int:
    value = await conn.fetchval(
        """INSERT INTO index_meta (key, value) VALUES ('index_version', '1')
           ON CONFLICT (key) DO UPDATE SET value = (index_meta.value::int + 1)::text
           RETURNING value"""
    )
    return int(value)
