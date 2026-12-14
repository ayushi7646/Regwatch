"""Failover and structured-output logic with scripted (mock) providers."""

from collections import deque

from pydantic import BaseModel

from core.cache import Cache
from core.config import Settings
from llm.base import LLMRequest, LLMResponse, ProviderError, ProviderRequestError, ProviderServerError
from llm.client import LLMClient
from llm.resilience import BreakerState, CircuitBreaker


class Verdict(BaseModel):
    label: str
    score: int


FALLBACK = Verdict(label="UNKNOWN", score=0)


class ScriptedProvider:
    """Plays back a script of responses (str) or errors (ProviderError instances)."""

    def __init__(self, name: str, script: list) -> None:
        self.name = name
        self.model = f"{name}-model"
        self.script = deque(script)
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        item = self.script.popleft()
        if isinstance(item, ProviderError):
            raise item
        return LLMResponse(item, self.name, self.model, 10, 5, 1.0)


class DictRedis:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    async def get(self, k: str) -> str | None:
        return self.data.get(k)

    async def set(self, k: str, v: str, ex: int) -> None:
        self.data[k] = v
        self.ttls[k] = ex


def _client(*providers: ScriptedProvider, threshold: int = 5, cache: Cache | None = None) -> LLMClient:
    s = Settings(
        _env_file=None,
        environment="test",
        llm_max_retries=3,
        llm_backoff_base_s=0.001,
        llm_backoff_max_s=0.002,
        circuit_failure_threshold=threshold,
    )
    pairs = [(p, CircuitBreaker(p.name, threshold, 60)) for p in providers]
    return LLMClient(pairs, s, cache or Cache(None, 1))  # type: ignore[arg-type]


OK = '{"label": "FULL_GAP", "score": 3}'


async def test_primary_success() -> None:
    gem = ScriptedProvider("gemini", [OK])
    res = await _client(gem, ScriptedProvider("groq", [])).generate_structured(Verdict, "s", "u", FALLBACK)
    assert res.value == Verdict(label="FULL_GAP", score=3)
    assert res.provider == "gemini"
    assert not res.fallback_used
    assert "JSON schema" in gem.requests[0].user


async def test_failover_on_repeated_5xx_after_retries() -> None:
    gem = ScriptedProvider("gemini", [ProviderServerError("gemini", "503")] * 3)
    groq = ScriptedProvider("groq", [OK])
    res = await _client(gem, groq).generate_structured(Verdict, "s", "u", FALLBACK)
    assert res.provider == "groq"
    assert len(gem.requests) == 3
    assert [c.outcome for c in res.calls] == ["provider_error", "ok"]


async def test_failover_immediately_on_non_retryable() -> None:
    gem = ScriptedProvider("gemini", [ProviderRequestError("gemini", "401")])
    res = await _client(gem, ScriptedProvider("groq", [OK])).generate_structured(Verdict, "s", "u", FALLBACK)
    assert res.provider == "groq"
    assert len(gem.requests) == 1


async def test_parse_failure_repaired_with_error_in_prompt() -> None:
    gem = ScriptedProvider("gemini", ['{"label": "FULL_GAP"}', OK])  # first misses 'score'
    res = await _client(gem, ScriptedProvider("groq", [])).generate_structured(Verdict, "s", "u", FALLBACK)
    assert res.provider == "gemini"
    assert res.value.score == 3
    assert "rejected by the validator" in gem.requests[1].user
    assert "score" in gem.requests[1].user  # the actual validation error is fed back


async def test_markdown_fenced_json_is_accepted() -> None:
    gem = ScriptedProvider("gemini", ["```json\n" + OK + "\n```"])
    res = await _client(gem).generate_structured(Verdict, "s", "u", FALLBACK)
    assert res.value.label == "FULL_GAP"


async def test_repeated_parse_failure_fails_over() -> None:
    gem = ScriptedProvider("gemini", ["not json", "still not json"])
    groq = ScriptedProvider("groq", [OK])
    res = await _client(gem, groq).generate_structured(Verdict, "s", "u", FALLBACK)
    assert res.provider == "groq"
    assert [c.outcome for c in res.calls] == ["parse_error", "parse_error", "ok"]


async def test_all_providers_fail_returns_safe_fallback() -> None:
    gem = ScriptedProvider("gemini", [ProviderServerError("gemini", "500")] * 3)
    groq = ScriptedProvider("groq", ["bad", "bad"])
    res = await _client(gem, groq).generate_structured(Verdict, "s", "u", FALLBACK)
    assert res.fallback_used
    assert res.value == FALLBACK
    assert res.provider is None
    assert len(res.errors) == 3


async def test_open_circuit_skips_provider_without_calling_it() -> None:
    gem = ScriptedProvider("gemini", [ProviderServerError("gemini", "500")] * 3)
    groq = ScriptedProvider("groq", [OK, OK])
    client = _client(gem, groq, threshold=3)
    await client.generate_structured(Verdict, "s", "u1", FALLBACK)
    assert client.providers[0][1].state == BreakerState.OPEN
    res = await client.generate_structured(Verdict, "s", "u2", FALLBACK)
    assert len(gem.requests) == 3  # not called again while open
    assert res.provider == "groq"
    assert res.calls[0].outcome == "circuit_open"


async def test_validated_response_cached_and_reused() -> None:
    cache = Cache(DictRedis(), 1)  # type: ignore[arg-type]
    gem = ScriptedProvider("gemini", [OK])
    client = _client(gem, cache=cache)
    first = await client.generate_structured(Verdict, "s", "u", FALLBACK)
    second = await client.generate_structured(Verdict, "s", "u", FALLBACK)
    assert first.value == second.value
    assert len(gem.requests) == 1
    assert second.calls[0].cached
    assert list(cache._redis.ttls.values()) == [client.settings.cache_ttl_llm_s]  # type: ignore[union-attr]
