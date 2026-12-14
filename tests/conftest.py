"""Shared fixtures.

Integration fixtures need REGWATCH_TEST_POSTGRES_DSN (a server where the user may CREATE
DATABASE) and REGWATCH_TEST_REDIS_URL. Each test gets a throwaway Postgres database; Qdrant
runs in local (in-process) mode, the same engine code as the server with no network.
"""

import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import urlsplit, urlunsplit

import asyncpg
import httpx
import pytest
from fastapi import FastAPI
from qdrant_client import AsyncQdrantClient

from core.db import apply_schema

PG_DSN = os.getenv("REGWATCH_TEST_POSTGRES_DSN")
REDIS_URL = os.getenv("REGWATCH_TEST_REDIS_URL")

needs_pg = pytest.mark.skipif(not PG_DSN, reason="REGWATCH_TEST_POSTGRES_DSN not set")
needs_redis = pytest.mark.skipif(not REDIS_URL, reason="REGWATCH_TEST_REDIS_URL not set")


@asynccontextmanager
async def running_client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    """httpx's ASGITransport skips lifespan events, so run startup/shutdown explicitly."""
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


def _with_db(dsn: str, db: str) -> str:
    parts = urlsplit(dsn)
    return urlunsplit(parts._replace(path=f"/{db}"))


@pytest.fixture
async def pg_dsn() -> AsyncIterator[str]:
    assert PG_DSN
    name = f"regwatch_test_{uuid.uuid4().hex[:10]}"
    admin = await asyncpg.connect(PG_DSN)
    await admin.execute(f'CREATE DATABASE "{name}"')
    try:
        yield _with_db(PG_DSN, name)
    finally:
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()


@pytest.fixture
async def pg_pool(pg_dsn: str) -> AsyncIterator[asyncpg.Pool]:
    pool = await asyncpg.create_pool(pg_dsn, min_size=1, max_size=5)
    await apply_schema(pool)
    yield pool
    await pool.close()


@pytest.fixture
async def qdrant() -> AsyncIterator[AsyncQdrantClient]:
    client = AsyncQdrantClient(location=":memory:")
    yield client
    await client.close()
