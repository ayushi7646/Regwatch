"""Provider HTTP handling, using httpx.MockTransport with the providers' real response shapes."""

import json

import httpx
import pytest

from llm.base import (
    LLMRequest,
    ProviderRateLimitedError,
    ProviderRequestError,
    ProviderServerError,
    ProviderTimeoutError,
)
from llm.providers import GeminiProvider, GroqProvider

REQ = LLMRequest(system="sys", user="usr", temperature=0.1, max_output_tokens=100)
SECRET = "sk-test-SECRET-123"


def _gemini(handler) -> GeminiProvider:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GeminiProvider(client, SECRET, "gemini-test", "https://gemini.test/v1beta", timeout_s=5)


def _groq(handler) -> GroqProvider:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GroqProvider(client, SECRET, "groq-test", "https://groq.test/openai/v1", timeout_s=5)


async def test_gemini_request_shape_and_response_parsing() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers["x-goog-api-key"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": '{"a": 1}'}]}}
                ],
                "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 7},
            },
        )

    resp = await _gemini(handler).generate(REQ)
    assert seen["url"] == "https://gemini.test/v1beta/models/gemini-test:generateContent"
    assert seen["key"] == SECRET
    assert SECRET not in seen["url"]
    assert seen["body"]["generationConfig"] == {
        "temperature": 0.1,
        "maxOutputTokens": 100,
        "responseMimeType": "application/json",
    }
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "sys"
    assert resp.text == '{"a": 1}'  # thought parts excluded
    assert (resp.provider, resp.input_tokens, resp.output_tokens) == ("gemini", 11, 7)


async def test_groq_request_shape_and_response_parsing() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"b": 2}'}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            },
        )

    resp = await _groq(handler).generate(REQ)
    assert seen["auth"] == f"Bearer {SECRET}"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert (resp.text, resp.provider, resp.output_tokens) == ('{"b": 2}', "groq", 3)


@pytest.mark.parametrize(
    ("status", "headers", "exc_type"),
    [
        (429, {"retry-after": "7"}, ProviderRateLimitedError),
        (500, {}, ProviderServerError),
        (503, {}, ProviderServerError),
        (400, {}, ProviderRequestError),
        (401, {}, ProviderRequestError),
    ],
)
async def test_http_errors_map_to_taxonomy(status: int, headers: dict, exc_type: type) -> None:
    provider = _groq(lambda _r: httpx.Response(status, headers=headers, text="error body"))
    with pytest.raises(exc_type) as exc:
        await provider.generate(REQ)
    assert SECRET not in str(exc.value)
    if status == 429:
        assert exc.value.retry_after_s == 7.0


@pytest.mark.parametrize(
    ("make", "status", "text", "expected"),
    [
        # Gemini answers 404 for an unknown or retired model name.
        (_gemini, 404, '{"error": {"message": "models/gemini-test is not found"}}', "set REGWATCH_GEMINI_MODEL"),
        # Groq answers 400 with a decommission notice.
        (
            _groq,
            400,
            '{"error": {"code": "model_decommissioned", "message": "The model has been decommissioned"}}',
            "set REGWATCH_GROQ_MODEL",
        ),
        (_groq, 401, '{"error": {"message": "Invalid API Key"}}', "check REGWATCH_GROQ_API_KEY"),
        (_gemini, 403, '{"error": {"message": "API key not valid"}}', "check REGWATCH_GEMINI_API_KEY"),
        # An ordinary bad request keeps the plain message.
        (_groq, 400, '{"error": {"message": "max_completion_tokens too large"}}', "request rejected 400"),
    ],
)
async def test_dead_key_and_retired_model_name_the_setting_to_fix(make, status, text, expected) -> None:
    provider = make(lambda _r: httpx.Response(status, text=text))
    with pytest.raises(ProviderRequestError) as exc:
        await provider.generate(REQ)
    assert expected in str(exc.value)
    assert SECRET not in str(exc.value)
    if "MODEL" in expected:
        assert provider.model in str(exc.value)


async def test_timeout_maps_to_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderTimeoutError):
        await _gemini(handler).generate(REQ)


async def test_connection_error_is_retryable_server_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ProviderServerError) as exc:
        await _gemini(handler).generate(REQ)
    assert exc.value.retryable


async def test_gemini_blocked_prompt_is_request_error() -> None:
    provider = _gemini(lambda _r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}))
    with pytest.raises(ProviderRequestError, match="SAFETY"):
        await provider.generate(REQ)
