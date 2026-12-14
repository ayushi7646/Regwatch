from dataclasses import dataclass
from typing import Protocol


class ProviderError(Exception):
    """Base for provider failures. `retryable` decides retry-then-failover vs immediate failover."""

    retryable = False

    def __init__(self, provider: str, message: str) -> None:
        super().__init__(f"{provider}: {message}")
        self.provider = provider


class ProviderTimeoutError(ProviderError):
    retryable = True


class ProviderServerError(ProviderError):
    retryable = True


class ProviderRateLimitedError(ProviderError):
    retryable = True

    def __init__(self, provider: str, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(provider, message)
        self.retry_after_s = retry_after_s


class ProviderRequestError(ProviderError):
    """4xx other than 429 (bad request, auth, model not found): retrying the same call won't help."""


@dataclass(frozen=True)
class LLMRequest:
    system: str
    user: str
    temperature: float
    max_output_tokens: int
    json_mode: bool = True


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class LLMProvider(Protocol):
    name: str
    model: str

    async def generate(self, request: LLMRequest) -> LLMResponse: ...
