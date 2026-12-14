from app.ratelimit import InMemoryWindow, RateLimiter
from app.security import key_id


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def test_window_slides_rather_than_resetting() -> None:
    clock = Clock()
    w = InMemoryWindow(limit=2, window_s=10, clock=clock)
    assert w.hit("k").allowed
    clock.t = 104
    assert w.hit("k").allowed
    clock.t = 105
    blocked = w.hit("k")
    assert not blocked.allowed
    assert blocked.retry_after_s == 5
    clock.t = 110.01
    assert w.hit("k").allowed  # t=100 slid out; t=104 still counts
    assert not w.hit("k").allowed


def test_buckets_are_per_key() -> None:
    w = InMemoryWindow(limit=1, window_s=10, clock=Clock())
    assert w.hit("a").allowed
    assert w.hit("b").allowed
    assert not w.hit("a").allowed


async def test_limiter_without_redis_uses_local_window() -> None:
    rl = RateLimiter(None, limit=1, window_s=60)
    assert (await rl.hit("k")).allowed
    assert not (await rl.hit("k")).allowed


def test_key_id_is_stable_and_not_the_key() -> None:
    assert key_id("secret-key") == key_id("secret-key")
    assert key_id("secret-key") != key_id("secret-kez")
    assert "secret" not in key_id("secret-key")
    assert len(key_id("x")) == 12
