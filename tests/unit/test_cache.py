import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from core.cache import Cache, build_key


def test_key_is_deterministic_and_order_insensitive_for_dicts() -> None:
    a = build_key("retr", "q", {"doc_type": "policy", "effective_on": None}, 3)
    b = build_key("retr", "q", {"effective_on": None, "doc_type": "policy"}, 3)
    assert a == b
    assert a.startswith("rw:retr:")
    assert len(a.split(":")[2]) == 64


@pytest.mark.parametrize(
    "other",
    [("q2", {"doc_type": "policy"}, 3), ("q", {"doc_type": "bulletin"}, 3), ("q", {"doc_type": "policy"}, 4)],
    ids=["query", "filters", "index_version"],
)
def test_any_input_change_changes_key(other: tuple) -> None:
    assert build_key("retr", "q", {"doc_type": "policy"}, 3) != build_key("retr", *other)


def test_namespace_separates_keys() -> None:
    assert build_key("llm", "x") != build_key("retr", "x")


class _DeadRedis:
    def __init__(self) -> None:
        self.calls = 0

    async def get(self, _key: str) -> bytes:
        self.calls += 1
        raise RedisConnectionError("down")

    async def set(self, *_a: object, **_k: object) -> None:
        self.calls += 1
        raise RedisConnectionError("down")


async def test_redis_down_means_miss_and_backoff() -> None:
    redis = _DeadRedis()
    cache = Cache(redis, down_backoff_s=60)  # type: ignore[arg-type]
    assert await cache.get_json("k") is None
    await cache.set_json("k", {"a": 1}, 10)
    assert await cache.get_json("k") is None
    assert redis.calls == 1  # after the first failure, Redis is not hammered during the backoff window


async def test_no_redis_configured_is_a_noop() -> None:
    cache = Cache(None, down_backoff_s=1)
    await cache.set_json("k", 1, 10)
    assert await cache.get_json("k") is None
