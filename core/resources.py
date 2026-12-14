"""Connections to backing services, plus the readiness probes for each.

All clients are created lazily so the API process starts even when a dependency
is down; /ready reports which one is missing instead of the process crash-looping.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import asyncpg
import structlog
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis

from core.config import Settings

log = structlog.get_logger("resources")


@dataclass
class Resources:
    pg_pool: asyncpg.Pool
    redis: Redis
    qdrant: AsyncQdrantClient

    @classmethod
    async def open(cls, settings: Settings) -> "Resources":
        pg_pool = asyncpg.create_pool(
            dsn=settings.postgres_dsn.get_secret_value(),
            min_size=0,  # no eager connection: startup must not depend on Postgres being up
            max_size=settings.postgres_pool_max_size,
            timeout=settings.postgres_timeout_s,
            command_timeout=settings.postgres_timeout_s,
        )
        await pg_pool  # initialises the pool object; with min_size=0 this opens no sockets
        redis = Redis.from_url(
            settings.redis_url.get_secret_value(),
            socket_timeout=settings.redis_timeout_s,
            socket_connect_timeout=settings.redis_timeout_s,
        )
        api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        # check_compatibility=False: the client's version probe is a *blocking* HTTP call made in
        # __init__, which would stall the event loop at startup. Versions are pinned together
        # instead (client 1.20.x <-> image v1.20.0) and reachability is covered by /ready.
        qdrant = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=api_key,
            timeout=int(settings.qdrant_timeout_s),
            check_compatibility=False,
        )
        return cls(pg_pool=pg_pool, redis=redis, qdrant=qdrant)

    async def close(self) -> None:
        await asyncio.gather(self.pg_pool.close(), self.redis.aclose(), self.qdrant.close(), return_exceptions=True)


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    latency_ms: float
    error: str | None = None


async def run_check(probe: Callable[[], Awaitable[object]], timeout_s: float) -> CheckResult:
    """Run one probe with a hard timeout. Never raises: failures become ok=False."""
    start = time.perf_counter()
    try:
        await asyncio.wait_for(probe(), timeout=timeout_s)
        return CheckResult(ok=True, latency_ms=round((time.perf_counter() - start) * 1000, 2))
    except Exception as exc:  # readiness must report, not propagate
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        reason = "timeout" if isinstance(exc, TimeoutError) else type(exc).__name__
        return CheckResult(ok=False, latency_ms=elapsed, error=reason)


async def check_all(res: Resources, settings: Settings) -> dict[str, CheckResult]:
    probes = {
        "postgres": (lambda: res.pg_pool.fetchval("SELECT 1"), settings.postgres_timeout_s),
        "redis": (res.redis.ping, settings.redis_timeout_s),
        "qdrant": (res.qdrant.get_collections, settings.qdrant_timeout_s),
    }
    results = await asyncio.gather(*(run_check(fn, t) for fn, t in probes.values()))
    checks = dict(zip(probes, results, strict=True))
    for name, result in checks.items():
        if not result.ok:
            log.warning("dependency_unavailable", dependency=name, reason=result.error)
    return checks
