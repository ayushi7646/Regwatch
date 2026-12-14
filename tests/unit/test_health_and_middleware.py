import asyncio
import json

import pytest
import structlog

import app.main as app_main
from app.main import create_app
from core.config import Settings
from core.resources import Resources, run_check
from tests.conftest import running_client


class _FakePool:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    async def fetchval(self, _sql: str) -> int:
        self.calls += 1
        if self.fail:
            raise ConnectionRefusedError
        return 1

    async def close(self) -> None:
        return None


class _FakeRedis:
    def __init__(self, hang: bool = False) -> None:
        self.hang = hang

    async def ping(self) -> bool:
        if self.hang:
            await asyncio.sleep(10)
        return True

    async def aclose(self) -> None:
        return None


class _FakeQdrant:
    async def get_collections(self) -> list[str]:
        return []

    async def close(self) -> None:
        return None


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, environment="test", redis_timeout_s=0.05, log_json=True)


class _FakeServices:
    """Stands in for app.services.Services so these tests exercise only HTTP plumbing."""

    def __init__(self, settings: Settings, resources: Resources) -> None:
        self.settings = settings
        self.resources = resources
        self.models_status = "disabled"
        self.llm = None

    async def startup(self) -> None:
        return None

    async def shutdown(self) -> None:
        await self.resources.close()


def _patch_resources(monkeypatch: pytest.MonkeyPatch, res: Resources) -> None:
    async def _open(_cls: type[Resources], _settings: Settings) -> Resources:
        return res

    monkeypatch.setattr(Resources, "open", classmethod(_open))
    monkeypatch.setattr(app_main, "Services", _FakeServices)


async def test_health_does_not_touch_dependencies(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    pool = _FakePool(fail=True)
    _patch_resources(monkeypatch, Resources(pg_pool=pool, redis=_FakeRedis(), qdrant=_FakeQdrant()))
    async with running_client(create_app(settings)) as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert pool.calls == 0


async def test_ready_200_when_all_dependencies_up(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    _patch_resources(monkeypatch, Resources(pg_pool=_FakePool(), redis=_FakeRedis(), qdrant=_FakeQdrant()))
    async with running_client(create_app(settings)) as client:
        resp = await client.get("/ready")
    body = resp.json()
    assert resp.status_code == 200
    assert body["status"] == "ready"
    assert all(c["ok"] for c in body["checks"].values())


async def test_ready_503_names_the_failing_dependency(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    res = Resources(pg_pool=_FakePool(fail=True), redis=_FakeRedis(hang=True), qdrant=_FakeQdrant())
    _patch_resources(monkeypatch, res)
    async with running_client(create_app(settings)) as client:
        resp = await client.get("/ready")
    checks = resp.json()["checks"]
    assert resp.status_code == 503  # Postgres is critical
    assert resp.json()["status"] == "not_ready"
    assert checks["postgres"] == {
        "ok": False,
        "latency_ms": checks["postgres"]["latency_ms"],
        "error": "ConnectionRefusedError",
    }
    assert checks["redis"]["error"] == "timeout"
    assert checks["redis"]["latency_ms"] < 1000  # 50 ms timeout honoured, not the 10 s hang
    assert checks["qdrant"]["ok"] is True


async def test_redis_down_is_degraded_not_unready(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    _patch_resources(monkeypatch, Resources(pg_pool=_FakePool(), redis=_FakeRedis(hang=True), qdrant=_FakeQdrant()))
    async with running_client(create_app(settings)) as client:
        resp = await client.get("/ready")
    assert resp.status_code == 200
    assert resp.json()["status"] == "degraded"
    assert resp.json()["checks"]["redis"]["error"] == "timeout"


async def test_run_check_never_raises() -> None:
    async def boom() -> None:
        raise RuntimeError("x")

    result = await run_check(boom, timeout_s=1)
    assert result.ok is False
    assert result.error == "RuntimeError"


async def test_request_id_generated_and_returned(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    _patch_resources(monkeypatch, Resources(pg_pool=_FakePool(), redis=_FakeRedis(), qdrant=_FakeQdrant()))
    async with running_client(create_app(settings)) as client:
        a = await client.get("/health")
        b = await client.get("/health")
    assert len(a.headers["x-request-id"]) == 32
    assert a.headers["x-request-id"] != b.headers["x-request-id"]


@pytest.mark.parametrize(
    ("incoming", "kept"),
    [("abc-123_X.y", True), ("has spaces in it", False), ("x" * 65, False), ('{"inject":1}', False)],
)
async def test_incoming_request_id_validated(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, incoming: str, kept: bool
) -> None:
    _patch_resources(monkeypatch, Resources(pg_pool=_FakePool(), redis=_FakeRedis(), qdrant=_FakeQdrant()))
    async with running_client(create_app(settings)) as client:
        resp = await client.get("/health", headers={"x-request-id": incoming})
    returned = resp.headers["x-request-id"]
    assert (returned == incoming) is kept
    if not kept:
        assert len(returned) == 32  # replaced with a fresh uuid4 hex


async def test_request_id_reaches_logs_emitted_inside_handlers(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    res = Resources(pg_pool=_FakePool(fail=True), redis=_FakeRedis(), qdrant=_FakeQdrant())
    _patch_resources(monkeypatch, res)
    structlog.reset_defaults()
    async with running_client(create_app(settings)) as client:
        await client.get("/ready", headers={"x-request-id": "trace-42"})
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    inside = [line for line in lines if line["event"] == "dependency_unavailable"]
    done = [line for line in lines if line["event"] == "request_completed"]
    assert inside
    assert inside[0]["request_id"] == "trace-42"
    assert done[0]["request_id"] == "trace-42"
    assert done[0]["status"] == 503
