"""LangGraph Postgres checkpointer. The psycopg pool opens without waiting and the
checkpoint tables are created on first use, so the API can boot while Postgres is down."""

import asyncio

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool


class Checkpointer:
    def __init__(self, dsn: str, max_size: int, timeout_s: float) -> None:
        self.pool = AsyncConnectionPool(
            conninfo=dsn,
            max_size=max_size,
            open=False,
            timeout=timeout_s,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        )
        self.saver = AsyncPostgresSaver(self.pool)  # type: ignore[arg-type]
        self._ready = False
        self._lock = asyncio.Lock()

    async def open(self) -> None:
        await self.pool.open(wait=False)

    async def ensure_ready(self) -> None:
        if self._ready:
            return
        async with self._lock:
            if not self._ready:
                await self.saver.setup()  # idempotent migrations for checkpoint tables
                self._ready = True

    async def close(self) -> None:
        await self.pool.close()
