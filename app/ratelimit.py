"""Sliding-window-log rate limiter.

Redis: one sorted set per API key, scored by request time. A Lua script trims entries older
than the window, counts, and admits or rejects in a single atomic step, so concurrent
requests across API replicas cannot both slip past the limit.

If Redis is unreachable the limiter falls back to an in-process window (per replica). That
keeps abuse protection on during a Redis outage at the cost of per-replica (not global)
accounting: a deliberate availability-over-precision trade-off.
"""

import math
import time
import uuid
from collections import deque
from dataclasses import dataclass

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError

log = structlog.get_logger("ratelimit")

_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
local count = redis.call('ZCARD', key)
if count < limit then
  redis.call('ZADD', key, now, ARGV[4])
  redis.call('PEXPIRE', key, window)
  return {1, 0}
end
local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
return {0, tonumber(oldest[2]) + window - now}
"""


@dataclass(frozen=True)
class Decision:
    allowed: bool
    retry_after_s: int = 0


class InMemoryWindow:
    def __init__(self, limit: int, window_s: float, clock=time.monotonic) -> None:
        self.limit = limit
        self.window_s = window_s
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def hit(self, key: str) -> Decision:
        now = self._clock()
        q = self._hits.setdefault(key, deque())
        while q and q[0] <= now - self.window_s:
            q.popleft()
        if len(q) < self.limit:
            q.append(now)
            return Decision(True)
        return Decision(False, max(1, math.ceil(q[0] + self.window_s - now)))


class RateLimiter:
    def __init__(self, redis: Redis | None, limit: int, window_s: int) -> None:
        self.redis = redis
        self.limit = limit
        self.window_ms = window_s * 1000
        self.fallback = InMemoryWindow(limit, window_s)
        self._script = redis.register_script(_LUA) if redis is not None else None

    async def hit(self, key_id: str) -> Decision:
        if self._script is None:
            return self.fallback.hit(key_id)
        now_ms = int(time.time() * 1000)
        try:
            allowed, wait_ms = await self._script(
                keys=[f"rw:rl:{key_id}"],
                args=[now_ms, self.window_ms, self.limit, f"{now_ms}-{uuid.uuid4().hex[:8]}"],
            )
        except (RedisError, OSError, TimeoutError) as exc:
            log.warning("rate_limiter_redis_unavailable_using_local_window", error=type(exc).__name__)
            return self.fallback.hit(key_id)
        if allowed:
            return Decision(True)
        return Decision(False, max(1, math.ceil(int(wait_ms) / 1000)))
