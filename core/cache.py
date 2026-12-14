"""Redis cache with graceful degradation.

If Redis is down, every call becomes a miss (and sets become no-ops) and a warning is
logged once per backoff window, so a dead Redis costs one timeout per window instead of
one per request. The app keeps working without the cache.
"""

import hashlib
import json
import time
from typing import Any

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError

log = structlog.get_logger("cache")


def build_key(namespace: str, *parts: object) -> str:
    """Deterministic key: namespace + sha256 of the canonical JSON of all parts.
    Every input that changes the result (query, filters, index version, model ids,
    params) must be part of the key."""
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return f"rw:{namespace}:{hashlib.sha256(canonical.encode()).hexdigest()}"


class Cache:
    def __init__(self, redis: Redis | None, down_backoff_s: float) -> None:
        self._redis = redis
        self._backoff = down_backoff_s
        self._down_until = 0.0

    def _available(self) -> bool:
        return self._redis is not None and time.monotonic() >= self._down_until

    def _mark_down(self, exc: Exception) -> None:
        if time.monotonic() >= self._down_until:
            log.warning("redis_unavailable_cache_bypassed", error=type(exc).__name__, retry_in_s=self._backoff)
        self._down_until = time.monotonic() + self._backoff

    async def get_json(self, key: str) -> Any | None:
        if not self._available():
            return None
        try:
            raw = await self._redis.get(key)  # type: ignore[union-attr]
        except (RedisError, OSError, TimeoutError) as exc:
            self._mark_down(exc)
            return None
        return json.loads(raw) if raw is not None else None

    async def set_json(self, key: str, value: Any, ttl_s: int) -> None:
        if not self._available():
            return
        try:
            await self._redis.set(key, json.dumps(value, default=str), ex=ttl_s)  # type: ignore[union-attr]
        except (RedisError, OSError, TimeoutError) as exc:
            self._mark_down(exc)
