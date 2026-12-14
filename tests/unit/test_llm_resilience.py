import random

import pytest

from llm.base import ProviderRateLimitedError, ProviderRequestError, ProviderServerError
from llm.context import estimate_tokens, fit_to_budget
from llm.resilience import BreakerState, CircuitBreaker, backoff_delay, call_with_retries


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_breaker_opens_after_threshold_and_blocks() -> None:
    b = CircuitBreaker("p", failure_threshold=3, cooldown_s=30, clock=FakeClock())
    for _ in range(2):
        b.record_failure()
    assert b.state == BreakerState.CLOSED
    assert b.allow()
    b.record_failure()
    assert b.state == BreakerState.OPEN
    assert not b.allow()


def test_success_resets_consecutive_failure_count() -> None:
    b = CircuitBreaker("p", failure_threshold=2, cooldown_s=30, clock=FakeClock())
    b.record_failure()
    b.record_success()
    b.record_failure()
    assert b.state == BreakerState.CLOSED


def test_half_open_allows_exactly_one_trial() -> None:
    clock = FakeClock()
    b = CircuitBreaker("p", failure_threshold=1, cooldown_s=30, clock=clock)
    b.record_failure()
    clock.t += 29
    assert not b.allow()
    clock.t += 1
    assert b.state == BreakerState.HALF_OPEN
    assert b.allow() is True
    assert b.allow() is False  # second caller during the trial is rejected


def test_half_open_success_closes_failure_reopens() -> None:
    clock = FakeClock()
    b = CircuitBreaker("p", failure_threshold=1, cooldown_s=10, clock=clock)
    b.record_failure()
    clock.t += 10
    assert b.allow()
    b.record_failure()
    assert b.state == BreakerState.OPEN  # trial failed -> open again, new cooldown
    clock.t += 10
    assert b.allow()
    b.record_success()
    assert b.state == BreakerState.CLOSED
    assert b.allow()


@pytest.mark.parametrize("attempt", [1, 2, 3, 6, 10])
def test_backoff_full_jitter_bounds(attempt: int) -> None:
    rng = random.Random(0)  # noqa: S311 - seeded for a deterministic test
    cap = min(8.0, 0.5 * 2 ** (attempt - 1))
    delays = [backoff_delay(attempt, 0.5, 8.0, rng) for _ in range(200)]
    assert all(0 <= d <= cap for d in delays)
    assert max(delays) > cap * 0.8  # jitter actually spreads across the range


async def test_retries_retryable_errors_then_succeeds() -> None:
    sleeps: list[float] = []
    calls = {"n": 0}

    async def fn() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ProviderServerError("p", "503")
        return "ok"

    async def sleep(d: float) -> None:
        sleeps.append(d)

    b = CircuitBreaker("p", 10, 30)
    assert await call_with_retries(fn, breaker=b, max_attempts=3, base_s=0.5, max_s=8, sleep=sleep) == "ok"
    assert calls["n"] == 3
    assert len(sleeps) == 2
    assert b.state == BreakerState.CLOSED


async def test_non_retryable_error_is_not_retried() -> None:
    calls = {"n": 0}

    async def fn() -> str:
        calls["n"] += 1
        raise ProviderRequestError("p", "401")

    with pytest.raises(ProviderRequestError):
        await call_with_retries(fn, breaker=CircuitBreaker("p", 10, 30), max_attempts=5, base_s=0.01, max_s=0.01)
    assert calls["n"] == 1


async def test_retry_after_header_is_respected_within_cap() -> None:
    sleeps: list[float] = []

    async def fn() -> str:
        if not sleeps:
            raise ProviderRateLimitedError("p", "429", retry_after_s=4.0)
        return "ok"

    async def sleep(d: float) -> None:
        sleeps.append(d)

    await call_with_retries(fn, breaker=CircuitBreaker("p", 10, 30), max_attempts=2, base_s=0.1, max_s=8, sleep=sleep)
    assert sleeps == [4.0]


async def test_retries_stop_when_breaker_opens() -> None:
    calls = {"n": 0}

    async def fn() -> str:
        calls["n"] += 1
        raise ProviderServerError("p", "500")

    async def sleep(_d: float) -> None:
        return None

    with pytest.raises(ProviderServerError):
        await call_with_retries(
            fn, breaker=CircuitBreaker("p", 2, 30), max_attempts=10, base_s=0.01, max_s=0.01, sleep=sleep
        )
    assert calls["n"] == 2


def test_fit_to_budget_keeps_rank_order_and_drops_lowest() -> None:
    items = ["a" * 300, "b" * 300, "c" * 300]  # 100 tokens each by estimate
    kept, dropped = fit_to_budget(items, lambda s: s, budget_tokens=260, reserved_tokens=50)
    assert kept == items[:2]
    assert dropped == items[2:]
    assert estimate_tokens("abcd") == 2
