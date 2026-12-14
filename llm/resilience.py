"""Circuit breaker and retry-with-backoff, kept free of I/O so they are easy to test."""

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import TypeVar

import structlog

from llm.base import ProviderError, ProviderRateLimitedError

T = TypeVar("T")
log = structlog.get_logger("llm.resilience")


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Opens after `failure_threshold` consecutive failures. After `cooldown_s` it lets a
    single trial call through (half-open): success closes it, failure re-opens it.

    Why per provider: when Gemini is hard-down, every request would otherwise pay the full
    retry-and-timeout cost before failing over. An open breaker fails over instantly."""

    def __init__(
        self,
        name: str,
        failure_threshold: int,
        cooldown_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._trial_in_flight = False

    @property
    def state(self) -> BreakerState:
        if self._state == BreakerState.OPEN and self._clock() - self._opened_at >= self.cooldown_s:
            return BreakerState.HALF_OPEN
        return self._state

    def allow(self) -> bool:
        state = self.state
        if state == BreakerState.CLOSED:
            return True
        if state == BreakerState.HALF_OPEN and not self._trial_in_flight:
            self._state = BreakerState.HALF_OPEN
            self._trial_in_flight = True
            log.info("circuit_half_open_trial", provider=self.name)
            return True
        return False

    def record_success(self) -> None:
        if self._state != BreakerState.CLOSED:
            log.info("circuit_closed", provider=self.name)
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._trial_in_flight = False

    def record_failure(self) -> None:
        self._trial_in_flight = False
        if self._state == BreakerState.HALF_OPEN:
            self._trip()
            return
        self._failures += 1
        if self._failures >= self.failure_threshold and self._state == BreakerState.CLOSED:
            self._trip()

    def _trip(self) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = self._clock()
        log.warning("circuit_opened", provider=self.name, failures=self._failures, cooldown_s=self.cooldown_s)


def backoff_delay(attempt: int, base_s: float, max_s: float, rng: random.Random) -> float:
    """Exponential backoff with full jitter: uniform(0, min(max, base * 2^(attempt-1))).
    Jitter spreads retries from many workers so they don't hit the provider in lockstep."""
    return rng.uniform(0, min(max_s, base_s * 2 ** (attempt - 1)))


async def call_with_retries(
    fn: Callable[[], Awaitable[T]],
    *,
    breaker: CircuitBreaker,
    max_attempts: int,
    base_s: float,
    max_s: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: random.Random | None = None,
) -> T:
    """Retry retryable ProviderErrors. Every failed attempt counts towards the breaker; a
    non-retryable error or an open breaker ends the loop immediately (caller fails over)."""
    rng = rng or random.Random()  # noqa: S311 - jitter, not crypto
    for attempt in range(1, max_attempts + 1):
        try:
            result = await fn()
        except ProviderError as exc:
            breaker.record_failure()
            last_attempt = attempt == max_attempts
            if not exc.retryable or last_attempt or not breaker.allow():
                raise
            delay = backoff_delay(attempt, base_s, max_s, rng)
            if isinstance(exc, ProviderRateLimitedError) and exc.retry_after_s:
                delay = min(max_s, max(delay, exc.retry_after_s))
            log.warning(
                "llm_retry",
                provider=exc.provider,
                attempt=attempt,
                error=type(exc).__name__,
                delay_s=round(delay, 2),
            )
            await sleep(delay)
        else:
            breaker.record_success()
            return result
    raise AssertionError("unreachable")  # pragma: no cover
