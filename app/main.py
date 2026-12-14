from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.routes import analyses, bulletins, health, policies, ui
from app.services import Services
from core.config import Settings, get_settings
from core.errors import RegWatchError
from core.limits import BodySizeLimitMiddleware
from core.logging import configure_logging
from core.middleware import RequestContextMiddleware
from core.resources import Resources

log = structlog.get_logger("app")


def _request_id() -> str | None:
    return structlog.contextvars.get_contextvars().get("request_id")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.services = Services(settings, await Resources.open(settings))
        await app.state.services.startup()
        log.info("startup", environment=settings.environment)
        yield
        await app.state.services.shutdown()
        log.info("shutdown")

    app = FastAPI(
        title="RegWatch",
        version="1.0.0",
        lifespan=lifespan,
        description="Agentic regulatory compliance engine",
    )
    # Starlette runs the last-added middleware first: request context wraps the size limit,
    # so even a 413 is logged with its request_id.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    app.add_middleware(RequestContextMiddleware)
    for r in (health.router, bulletins.router, analyses.router, policies.router, ui.router):
        app.include_router(r)

    @app.exception_handler(RegWatchError)
    async def domain_error(_request: Request, exc: RegWatchError) -> JSONResponse:
        log.warning("request_failed", error_type=type(exc).__name__, status=exc.status_code)
        return JSONResponse(
            status_code=exc.status_code, content={"detail": exc.public_message, "request_id": _request_id()}
        )

    @app.exception_handler(Exception)
    async def unhandled(_request: Request, exc: Exception) -> JSONResponse:
        # Log the full traceback server-side; never leak internals to the client.
        log.exception("unhandled_error", error_type=type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "Internal server error", "request_id": _request_id()})

    return app
