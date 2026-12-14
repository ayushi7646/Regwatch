"""End-to-end failover through the real provider classes, real retry/backoff and real
breakers. Only the network is replaced (httpx.MockTransport routing by host)."""

import httpx
import pytest
from pydantic import BaseModel

from core.cache import Cache
from core.config import Settings
from llm.client import LLMClient
from llm.providers import GeminiProvider, GroqProvider
from llm.resilience import CircuitBreaker

pytestmark = pytest.mark.integration


class Out(BaseModel):
    answer: str


def _build(gemini_status: list[int]) -> tuple[LLMClient, dict[str, int]]:
    hits = {"gemini": 0, "groq": 0}
    statuses = list(gemini_status)

    def route(request: httpx.Request) -> httpx.Response:
        if request.url.host == "gemini.test":
            hits["gemini"] += 1
            status = statuses.pop(0) if statuses else 503
            if status == 200:
                return httpx.Response(
                    200,
                    json={"candidates": [{"content": {"parts": [{"text": '{"answer": "from gemini"}'}]}}]},
                )
            return httpx.Response(status, headers={"retry-after": "0"})
        hits["groq"] += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"answer": "from groq"}'}}]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(route))
    s = Settings(
        _env_file=None,
        environment="test",
        llm_max_retries=3,
        llm_backoff_base_s=0.001,
        llm_backoff_max_s=0.005,
        circuit_failure_threshold=3,
        circuit_cooldown_s=60,
    )
    providers = [
        (
            GeminiProvider(http, "g-key", "g", "https://gemini.test/v1beta", 5),
            CircuitBreaker("gemini", 3, 60),
        ),
        (GroqProvider(http, "q-key", "q", "https://groq.test/openai/v1", 5), CircuitBreaker("groq", 3, 60)),
    ]
    return LLMClient(providers, s, Cache(None, 1)), hits  # type: ignore[arg-type]


async def test_gemini_429_then_recovers_without_failover() -> None:
    client, hits = _build([429, 200])
    res = await client.generate_structured(Out, "s", "u", Out(answer="fallback"))
    assert res.value.answer == "from gemini"
    assert hits == {"gemini": 2, "groq": 0}


async def test_gemini_down_fails_over_to_groq_then_breaker_short_circuits() -> None:
    client, hits = _build([503, 503, 503])
    first = await client.generate_structured(Out, "s", "u1", Out(answer="fallback"))
    assert first.value.answer == "from groq"
    assert hits["gemini"] == 3
    second = await client.generate_structured(Out, "s", "u2", Out(answer="fallback"))
    assert second.value.answer == "from groq"
    assert hits["gemini"] == 3  # breaker open: no more calls to the failing provider
