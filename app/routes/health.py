from dataclasses import asdict

from fastapi import APIRouter, Request, Response

from core.resources import check_all

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness: the process is up. Deliberately touches no dependency, so an
    orchestrator never restarts the API just because Postgres is down."""
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request, response: Response) -> dict[str, object]:
    """Readiness: can we serve real traffic? 503 only if Postgres or Qdrant is unreachable.
    Redis, the models and the LLM degrade gracefully, so they are reported but don't take
    the instance out of the load balancer."""
    services = request.app.state.services
    checks = await check_all(services.resources, services.settings)
    critical_ok = checks["postgres"].ok and checks["qdrant"].ok
    response.status_code = 200 if critical_ok else 503
    status = "not_ready" if not critical_ok else "ready" if all(c.ok for c in checks.values()) else "degraded"
    return {
        "status": status,
        "checks": {name: asdict(result) for name, result in checks.items()},
        "models": services.models_status,
        "llm_providers": [p.name for p, _ in services.llm.providers] if services.llm else [],
    }
