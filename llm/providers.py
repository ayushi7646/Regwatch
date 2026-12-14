"""Gemini and Groq over plain HTTP.

Plain httpx instead of vendor SDKs: one place controls timeouts and maps every failure to
the error taxonomy the failover logic depends on (timeout / 429 / 5xx / other 4xx). The
API key is sent only in a header and never appears in logs or exceptions.
"""

import time

import httpx

from llm.base import (
    LLMRequest,
    LLMResponse,
    ProviderError,
    ProviderRateLimitedError,
    ProviderRequestError,
    ProviderServerError,
    ProviderTimeoutError,
)


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return float(resp.headers["retry-after"])
    except (KeyError, ValueError):
        return None


_RETIRED_MARKERS = ("not found", "not_found", "decommission", "does not exist", "deprecated", "no longer")


def _rejection_message(provider: str, model: str, resp: httpx.Response) -> str:
    """Turn the two failures most likely months after setup (dead key, retired model) into an
    instruction that names the setting to change, instead of a bare status code."""
    env = f"REGWATCH_{provider.upper()}"
    body = resp.text[:200]
    if resp.status_code in (401, 403):
        return f"API key rejected ({resp.status_code}): check {env}_API_KEY. Provider said: {body}"
    lowered = body.lower()
    if resp.status_code == 404 or ("model" in lowered and any(m in lowered for m in _RETIRED_MARKERS)):
        return (
            f"model '{model}' was not found and may have been retired ({resp.status_code}): "
            f"set {env}_MODEL to a current model. Provider said: {body}"
        )
    return f"request rejected {resp.status_code}: {body}"


async def _post(
    client: httpx.AsyncClient,
    provider: str,
    model: str,
    url: str,
    headers: dict[str, str],
    body: dict,
    timeout_s: float,
) -> dict:
    try:
        resp = await client.post(url, headers=headers, json=body, timeout=timeout_s)
    except httpx.TimeoutException as exc:
        raise ProviderTimeoutError(provider, f"timed out after {timeout_s}s") from exc
    except httpx.TransportError as exc:
        raise ProviderServerError(provider, f"transport error ({type(exc).__name__})") from exc
    if resp.status_code == 429:
        raise ProviderRateLimitedError(provider, "rate limited (429)", _retry_after(resp))
    if resp.status_code >= 500:
        raise ProviderServerError(provider, f"server error {resp.status_code}")
    if resp.status_code >= 400:
        raise ProviderRequestError(provider, _rejection_message(provider, model, resp))
    try:
        return resp.json()
    except ValueError as exc:
        raise ProviderServerError(provider, "non-JSON response body") from exc


class GeminiProvider:
    name = "gemini"

    def __init__(self, client: httpx.AsyncClient, api_key: str, model: str, base_url: str, timeout_s: float) -> None:
        self._client = client
        self._api_key = api_key
        self.model = model
        self._url = f"{base_url.rstrip('/')}/models/{model}:generateContent"
        self._timeout = timeout_s

    async def generate(self, request: LLMRequest) -> LLMResponse:
        body: dict = {
            "systemInstruction": {"parts": [{"text": request.system}]},
            "contents": [{"role": "user", "parts": [{"text": request.user}]}],
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_output_tokens,
            },
        }
        if request.json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        start = time.perf_counter()
        data = await _post(
            self._client, self.name, self.model, self._url, {"x-goog-api-key": self._api_key}, body, self._timeout
        )
        try:
            cand = data["candidates"][0]
            text = "".join(p.get("text", "") for p in cand["content"]["parts"] if not p.get("thought"))
        except (KeyError, IndexError, TypeError) as exc:
            reason = (data.get("promptFeedback") or {}).get("blockReason") or "no candidates"
            raise ProviderRequestError(self.name, f"empty response ({reason})") from exc
        usage = data.get("usageMetadata", {})
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=int(usage.get("promptTokenCount", 0)),
            output_tokens=int(usage.get("candidatesTokenCount", 0)),
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )


class GroqProvider:
    name = "groq"

    def __init__(self, client: httpx.AsyncClient, api_key: str, model: str, base_url: str, timeout_s: float) -> None:
        self._client = client
        self._api_key = api_key
        self.model = model
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._timeout = timeout_s

    async def generate(self, request: LLMRequest) -> LLMResponse:
        body: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "temperature": request.temperature,
            "max_completion_tokens": request.max_output_tokens,
        }
        if request.json_mode:
            body["response_format"] = {"type": "json_object"}
        start = time.perf_counter()
        data = await _post(
            self._client,
            self.name,
            self.model,
            self._url,
            {"Authorization": f"Bearer {self._api_key}"},
            body,
            self._timeout,
        )
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(self.name, "malformed response") from exc
        usage = data.get("usage", {})
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
