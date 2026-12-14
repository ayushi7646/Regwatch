import asyncio
from collections.abc import AsyncIterator

import pytest
from redis.asyncio import Redis

from app.ratelimit import RateLimiter
from tests.conftest import REDIS_URL, needs_redis

pytestmark = [pytest.mark.integration, needs_redis]


@pytest.fixture
async def redis() -> AsyncIterator[Redis]:
    r = Redis.from_url(REDIS_URL)
    await r.flushdb()
    yield r
    await r.flushdb()
    await r.aclose()


async def test_lua_sliding_window_is_atomic_and_expires(redis: Redis) -> None:
    rl = RateLimiter(redis, limit=5, window_s=1)
    results = await asyncio.gather(*(rl.hit("k") for _ in range(20)))  # concurrent burst
    assert sum(d.allowed for d in results) == 5  # never over-admits under concurrency
    assert all(d.retry_after_s >= 1 for d in results if not d.allowed)
    await asyncio.sleep(1.05)
    assert (await rl.hit("k")).allowed  # window slid
    assert await redis.pttl("rw:rl:k") > 0  # keys expire on their own
