"""LLM client: ordered providers (Gemini -> Groq), each behind retries and a circuit breaker,
with validated structured output.

Structured output strategy: JSON mode on the provider + the pydantic JSON schema in the
prompt + pydantic validation here. Native schema enforcement differs between providers;
validating ourselves gives identical guarantees whichever provider served the call.

Per provider:  call (with retries) -> parse/validate -> on failure, ONE repair call that
includes the validation error -> on second failure, count as a parse failure and fail over.
If every provider fails, return the caller's safe fallback and report why.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Generic, TypeVar

import structlog
from pydantic import BaseModel, ValidationError

from core.cache import Cache, build_key
from core.config import Settings
from llm.base import LLMProvider, LLMRequest, LLMResponse, ProviderError
from llm.resilience import CircuitBreaker, call_with_retries

T = TypeVar("T", bound=BaseModel)
log = structlog.get_logger("llm")

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


@dataclass
class CallRecord:
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cached: bool
    outcome: str  # ok | parse_error | provider_error | circuit_open


@dataclass
class StructuredResult(Generic[T]):
    value: T
    fallback_used: bool
    provider: str | None
    calls: list[CallRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def parse_json_model(text: str, schema: type[T]) -> T:
    cleaned = _FENCE.sub("", text.strip())
    return schema.model_validate(json.loads(cleaned))


def schema_instructions(schema: type[BaseModel]) -> str:
    return (
        "Respond with a single JSON object and nothing else. It must validate against this JSON schema:\n"
        + json.dumps(schema.model_json_schema(), separators=(",", ":"))
    )


class LLMClient:
    def __init__(self, providers: list[tuple[LLMProvider, CircuitBreaker]], settings: Settings, cache: Cache) -> None:
        if not providers:
            raise ValueError("at least one LLM provider is required")
        self.providers = providers
        self.settings = settings
        self.cache = cache

    def request(self, system: str, user: str) -> LLMRequest:
        return LLMRequest(
            system=system,
            user=user,
            temperature=self.settings.llm_temperature,
            max_output_tokens=self.settings.llm_max_output_tokens,
        )

    async def _call(self, provider: LLMProvider, breaker: CircuitBreaker, req: LLMRequest) -> LLMResponse:
        s = self.settings
        return await call_with_retries(
            lambda: provider.generate(req),
            breaker=breaker,
            max_attempts=s.llm_max_retries,
            base_s=s.llm_backoff_base_s,
            max_s=s.llm_backoff_max_s,
        )

    async def generate_structured(self, schema: type[T], system: str, user: str, fallback: T) -> StructuredResult[T]:
        req = self.request(system, user + "\n\n" + schema_instructions(schema))
        calls: list[CallRecord] = []
        errors: list[str] = []

        for provider, breaker in self.providers:
            key = build_key(
                "llm",
                provider.name,
                provider.model,
                req.system,
                req.user,
                req.temperature,
                req.max_output_tokens,
                schema.__name__,
            )
            cached = await self.cache.get_json(key)
            if cached is not None:
                try:
                    value = schema.model_validate(cached)
                    calls.append(CallRecord(provider.name, provider.model, 0, 0, 0.0, True, "ok"))
                    return StructuredResult(value, False, provider.name, calls, errors)
                except ValidationError:
                    pass  # schema changed since caching; treat as a miss

            if not breaker.allow():
                errors.append(f"{provider.name}: circuit open")
                calls.append(CallRecord(provider.name, provider.model, 0, 0, 0.0, False, "circuit_open"))
                log.warning("llm_provider_skipped_circuit_open", provider=provider.name)
                continue

            attempt_req = req
            for attempt in (1, 2):  # first try + one repair with the validation error
                try:
                    resp = await self._call(provider, breaker, attempt_req)
                except ProviderError as exc:
                    errors.append(str(exc))
                    calls.append(CallRecord(provider.name, provider.model, 0, 0, 0.0, False, "provider_error"))
                    log.warning("llm_failover", provider=provider.name, error=type(exc).__name__, detail=str(exc)[:300])
                    break
                try:
                    value = parse_json_model(resp.text, schema)
                except (ValidationError, json.JSONDecodeError) as exc:
                    detail = str(exc)[:1500]
                    calls.append(
                        CallRecord(
                            resp.provider,
                            resp.model,
                            resp.input_tokens,
                            resp.output_tokens,
                            resp.latency_ms,
                            False,
                            "parse_error",
                        )
                    )
                    errors.append(f"{provider.name}: invalid structured output (attempt {attempt})")
                    log.warning("llm_parse_failure", provider=provider.name, attempt=attempt, schema=schema.__name__)
                    if attempt == 1:
                        attempt_req = LLMRequest(
                            system=req.system,
                            user=(
                                req.user + "\n\nYour previous reply was rejected by the validator with this "
                                f"error:\n{detail}\nReturn ONLY a corrected JSON object."
                            ),
                            temperature=req.temperature,
                            max_output_tokens=req.max_output_tokens,
                        )
                        continue
                    breaker.record_failure()  # repeated parse failures count against the provider
                    break
                calls.append(
                    CallRecord(
                        resp.provider,
                        resp.model,
                        resp.input_tokens,
                        resp.output_tokens,
                        resp.latency_ms,
                        False,
                        "ok",
                    )
                )
                log.info(
                    "llm_call_served",
                    provider=resp.provider,
                    model=resp.model,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    latency_ms=resp.latency_ms,
                    schema=schema.__name__,
                    repaired=attempt == 2,
                )
                await self.cache.set_json(key, value.model_dump(mode="json"), self.settings.cache_ttl_llm_s)
                return StructuredResult(value, False, resp.provider, calls, errors)

        log.error("llm_all_providers_failed_using_fallback", schema=schema.__name__, errors=errors)
        return StructuredResult(fallback, True, None, calls, errors)
