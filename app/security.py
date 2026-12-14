"""API-key authentication and per-key rate limiting as FastAPI dependencies."""

import hashlib
import hmac

import structlog
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def key_id(raw_key: str) -> str:
    """Stable, non-reversible identifier for logs, audit and rate-limit buckets."""
    return hashlib.sha256(raw_key.encode()).hexdigest()[:12]


async def require_api_key(request: Request, api_key: str | None = Depends(_header)) -> str:
    configured = request.app.state.services.api_key_digests
    if not api_key or not configured:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key", headers={"WWW-Authenticate": "ApiKey"}
        )
    digest = hashlib.sha256(api_key.encode()).digest()
    # compare against every key without short-circuiting: no timing signal about which matched
    matched = False
    for known in configured:
        matched |= hmac.compare_digest(digest, known)
    if not matched:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key", headers={"WWW-Authenticate": "ApiKey"}
        )
    kid = key_id(api_key)
    structlog.contextvars.bind_contextvars(caller_id=kid)
    return kid


async def rate_limited(request: Request, kid: str = Depends(require_api_key)) -> str:
    decision = await request.app.state.services.rate_limiter.hit(kid)
    if not decision.allowed:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Rate limit exceeded",
            headers={"Retry-After": str(decision.retry_after_s)},
        )
    return kid
