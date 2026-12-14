"""HTTP API end to end: real app + lifespan, real Postgres, real Redis, Qdrant engine.
Models and LLM are test doubles injected after startup (see tests/fakes.py)."""

import json
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import asyncpg
import httpx
import pytest
from pydantic import SecretStr
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis

from app.main import create_app
from core.config import Settings
from core.resources import Resources
from llm.client import LLMClient
from llm.resilience import CircuitBreaker
from tests.conftest import REDIS_URL, needs_pg, needs_redis, running_client
from tests.fakes import HashingEmbedder, OverlapReranker, ScriptedLLM

pytestmark = [pytest.mark.integration, needs_pg, needs_redis]
DATA = Path(__file__).resolve().parents[2] / "data"
KEY = "test-key-123"
H = {"X-API-Key": KEY}

BULLETIN = b"""# Test KYC Directions

## 3. Periodic Updation

3.1 Regulated entities shall carry out periodic updation of KYC at least once every two years for high risk customers.
3.2 Regulated entities shall preserve KYC records for at least five years after the business relationship has ended.
"""


def _dead_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@asynccontextmanager
async def api_client(
    pg_dsn: str,
    qdrant: AsyncQdrantClient,
    *,
    redis_url: str | None = None,
    llm: ScriptedLLM | None = None,
    **overrides: object,
) -> AsyncIterator[tuple[httpx.AsyncClient, object]]:
    redis_url = redis_url or REDIS_URL
    settings = Settings(
        _env_file=None,
        environment="test",
        postgres_dsn=SecretStr(pg_dsn),
        redis_url=SecretStr(redis_url),
        qdrant_collection="test_chunks",
        load_models=False,
        api_keys=[SecretStr(KEY)],
        rerank_threshold=0.5,
        llm_max_retries=1,
        redis_timeout_s=0.2,
        llm_backoff_base_s=0.001,
        llm_backoff_max_s=0.001,
        sse_poll_interval_s=0.05,
        company_profile_path=str(DATA / "company_profile.md"),
        **overrides,
    )
    pool = await asyncpg.create_pool(pg_dsn, min_size=0, max_size=5)
    resources = Resources(
        pg_pool=pool,
        redis=Redis.from_url(redis_url, socket_timeout=0.2, socket_connect_timeout=0.2),
        qdrant=qdrant,
    )

    async def _open(_cls: type, _s: Settings) -> Resources:
        return resources

    mp = pytest.MonkeyPatch()
    mp.setattr(Resources, "open", classmethod(_open))
    try:
        app = create_app(settings)
        async with running_client(app) as client:
            services = app.state.services
            services.retriever.embedder = HashingEmbedder()
            services.retriever.reranker = OverlapReranker()
            if llm is not None:
                services.llm = LLMClient([(llm, CircuitBreaker("scripted", 5, 60))], settings, services.cache)
                services._ready = False
                await services.ensure_ready()
            yield client, services
    finally:
        mp.undo()


@pytest.fixture(autouse=True)
async def flush_redis() -> AsyncIterator[None]:
    r = Redis.from_url(REDIS_URL)
    await r.flushdb()
    yield
    await r.flushdb()
    await r.aclose()


async def _seed_policies(services: object) -> None:
    await services.ingestor().ingest_paths([DATA / "policies"], "policy")  # type: ignore[attr-defined]


async def test_health_open_everything_else_needs_a_key(pg_dsn: str, qdrant: AsyncQdrantClient) -> None:
    async with api_client(pg_dsn, qdrant) as (c, _):
        assert (await c.get("/health")).status_code == 200
        ready = await c.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"
        assert (await c.get("/policies")).status_code == 401
        assert (await c.get("/policies", headers={"X-API-Key": "wrong"})).status_code == 401
        assert (await c.get("/policies", headers=H)).status_code == 200


async def test_sliding_window_rate_limit_returns_429_with_retry_after(pg_dsn: str, qdrant: AsyncQdrantClient) -> None:
    async with api_client(pg_dsn, qdrant, rate_limit_requests=3, rate_limit_window_s=60) as (c, _):
        codes = [(await c.get("/policies", headers=H)).status_code for _ in range(3)]
        blocked = await c.get("/policies", headers=H)
    assert codes == [200, 200, 200]
    assert blocked.status_code == 429
    assert 1 <= int(blocked.headers["retry-after"]) <= 60


async def test_body_size_cap(pg_dsn: str, qdrant: AsyncQdrantClient) -> None:
    async with api_client(pg_dsn, qdrant, max_request_bytes=2048) as (c, _):
        big = await c.post("/bulletins", headers=H, files={"file": ("b.md", b"x" * 5000)})
        assert big.status_code == 413

        async def chunked():
            for _ in range(10):
                yield b"y" * 500

        streamed = await c.post("/analyses", headers={**H, "content-type": "application/json"}, content=chunked())
        assert streamed.status_code == 413


async def test_bulletin_upload_validation(pg_dsn: str, qdrant: AsyncQdrantClient) -> None:
    async with api_client(pg_dsn, qdrant) as (c, _):
        assert (await c.post("/bulletins", headers=H, files={"file": ("x.docx", b"PK..")})).status_code == 415
        assert (await c.post("/bulletins", headers=H, files={"file": ("e.md", b"   \n")})).status_code == 422
        short = await c.post("/bulletins", headers=H, files={"file": ("s.md", b"# T\n\n1.1 Too short.")})
        assert short.status_code == 422
        assert "too little text" in short.json()["detail"]
        ok = await c.post("/bulletins", headers=H, files={"file": ("kyc.md", BULLETIN)}, data={"title": "Test KYC"})
        assert ok.status_code == 201
        body = ok.json()
        assert body["status"] == "ingested"
        assert body["doc_id"] == "upload-kyc"
        assert body["chunks"] >= 1
        again = await c.post("/bulletins", headers=H, files={"file": ("kyc.md", BULLETIN)}, data={"title": "Test KYC"})
        assert again.json()["status"] == "unchanged"
        twin = await c.post("/bulletins", headers=H, files={"file": ("copy.md", BULLETIN)})
        assert twin.json() == {**twin.json(), "status": "duplicate", "duplicate_of": "upload-kyc"}


async def test_analysis_flow_with_sse_progress(pg_dsn: str, qdrant: AsyncQdrantClient) -> None:
    async with api_client(pg_dsn, qdrant, llm=ScriptedLLM()) as (c, services):
        await _seed_policies(services)
        up = await c.post("/bulletins", headers=H, files={"file": ("kyc.md", BULLETIN)})
        bid = up.json()["doc_id"]
        assert (await c.post("/analyses", headers=H, json={"bulletin_id": "nope"})).status_code == 404
        assert (await c.post("/analyses", headers=H, json={"bulletin_id": "nw-kyc-policy"})).status_code == 422
        assert (await c.post("/analyses", headers=H, json={"bulletin_id": "bad id!"})).status_code == 422

        start = await c.post("/analyses", headers={**H, "x-request-id": "trace-analysis-1"}, json={"bulletin_id": bid})
        assert start.status_code == 202
        run_id = start.json()["run_id"]

        stream = await c.get(f"/analyses/{run_id}/stream", headers=H)  # ends when the run finishes
        events = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith('data: {"')]
        seen = [(e["stage"], e["status"]) for e in events]
        assert seen[0] == ("run", "started")
        assert seen[-1] == ("run", "completed")
        for stage in ("extract_obligations", "retrieve_policies", "analyse_impact", "write_recommendations"):
            assert (stage, "started") in seen
            assert (stage, "completed") in seen
        assert "event: end" in stream.text

        # Polling endpoint returns the same events, pages by id and flags the end.
        polled = (await c.get(f"/analyses/{run_id}/events", headers=H)).json()
        assert [(e["stage"], e["status"]) for e in polled["events"]] == seen
        assert polled["finished"] is True
        mid = polled["events"][2]["id"]
        rest = (await c.get(f"/analyses/{run_id}/events?after={mid}", headers=H)).json()
        assert [e["id"] for e in rest["events"]] == [e["id"] for e in polled["events"][3:]]
        assert (await c.get(f"/analyses/{run_id}/events?after=-1", headers=H)).status_code == 422
        assert (await c.get("/analyses/nope/events", headers=H)).status_code == 404

        res = (await c.get(f"/analyses/{run_id}", headers=H)).json()
        assert res["status"] == "completed"
        assert res["result"]["summary"]["obligations"] == 2
        assert res["metrics"]["providers_served"] == {"scripted": 5}
        verdicts = {o["text"][:40]: o["verdict"] for o in res["result"]["obligations"]}
        assert set(verdicts.values()) <= {"FULL_GAP", "NO_AFFECTED_POLICY"}

        ck = (await c.get(f"/analyses/{run_id}/checkpoint", headers=H)).json()
        assert ck["next"] == []
        assert ck["status"] == "completed"
        assert (await c.post(f"/analyses/{run_id}/resume", headers=H)).status_code == 409

        pool = services.resources.pg_pool
        actions = [r["action"] for r in await pool.fetch("SELECT action FROM audit_log ORDER BY id")]
        assert actions[-3:] == ["bulletin_uploaded", "analysis_requested", "analysis_finished"]
        run_row = await pool.fetchrow("SELECT request_id FROM analysis_runs WHERE run_id=$1", run_id)
        assert run_row["request_id"] == "trace-analysis-1"  # request_id propagated into the run

        pols = (await c.get("/policies", headers=H)).json()
        assert len(pols) == 11
        assert all(p["chunks"] > 0 for p in pols)


async def test_no_llm_configured_gives_clear_503(pg_dsn: str, qdrant: AsyncQdrantClient) -> None:
    async with api_client(pg_dsn, qdrant) as (c, services):
        services.runner = None
        services.llm = None
        await _seed_policies(services)
        up = await c.post("/bulletins", headers=H, files={"file": ("kyc.md", BULLETIN)})
        resp = await c.post("/analyses", headers=H, json={"bulletin_id": up.json()["doc_id"]})
    assert resp.status_code == 503
    assert "LLM" in resp.json()["detail"]
    assert resp.json()["request_id"]


async def test_redis_down_app_still_works_without_cache(pg_dsn: str, qdrant: AsyncQdrantClient) -> None:
    dead = f"redis://127.0.0.1:{_dead_port()}/0"
    async with api_client(pg_dsn, qdrant, redis_url=dead, llm=ScriptedLLM(), rate_limit_requests=50) as (
        c,
        services,
    ):
        ready = await c.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "degraded"
        await _seed_policies(services)
        up = await c.post("/bulletins", headers=H, files={"file": ("kyc.md", BULLETIN)})
        assert up.status_code == 201
        run_id = (await c.post("/analyses", headers=H, json={"bulletin_id": up.json()["doc_id"]})).json()["run_id"]
        await c.get(f"/analyses/{run_id}/stream", headers=H)
        res = (await c.get(f"/analyses/{run_id}", headers=H)).json()
    assert res["status"] == "completed"


async def test_rate_limit_still_enforced_when_redis_down(pg_dsn: str, qdrant: AsyncQdrantClient) -> None:
    dead = f"redis://127.0.0.1:{_dead_port()}/0"
    async with api_client(pg_dsn, qdrant, redis_url=dead, rate_limit_requests=2) as (c, _):
        codes = [(await c.get("/policies", headers=H)).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


async def test_qdrant_down_gives_503_with_useful_message(pg_dsn: str) -> None:
    dead_q = AsyncQdrantClient(url=f"http://127.0.0.1:{_dead_port()}", timeout=1, check_compatibility=False)
    try:
        async with api_client(pg_dsn, dead_q) as (c, _):
            ready = await c.get("/ready")
            resp = await c.get("/policies", headers=H)
    finally:
        await dead_q.close()
    assert ready.status_code == 503
    assert ready.json()["checks"]["qdrant"]["ok"] is False
    assert resp.status_code == 503
    assert "Qdrant is unavailable" in resp.json()["detail"]


async def test_app_boots_and_reports_when_postgres_down(qdrant: AsyncQdrantClient) -> None:
    dead_pg = f"postgresql://x:y@127.0.0.1:{_dead_port()}/none"
    async with api_client(dead_pg, qdrant) as (c, _):
        live = await c.get("/health")
        ready = await c.get("/ready")
        resp = await c.get("/policies", headers=H)
    assert live.status_code == 200
    assert ready.status_code == 503
    assert ready.json()["checks"]["postgres"]["ok"] is False
    assert resp.status_code == 503
    assert "Postgres" in resp.json()["detail"]


async def test_ui_page_and_list_endpoints(pg_dsn: str, qdrant: AsyncQdrantClient) -> None:
    async with api_client(pg_dsn, qdrant, llm=ScriptedLLM()) as (c, services):
        page = await c.get("/")  # the UI is public: it holds no secrets and calls the authenticated API
        assert page.status_code == 200
        assert page.headers["content-type"].startswith("text/html")
        assert "RegWatch" in page.text
        assert "X-API-Key" in page.text
        assert "innerHTML" not in page.text  # untrusted document text must never be rendered as HTML
        assert (await c.get("/bulletins")).status_code == 401
        assert (await c.get("/analyses")).status_code == 401

        await _seed_policies(services)
        bid = (
            await c.post("/bulletins", headers=H, files={"file": ("kyc.md", BULLETIN)}, data={"title": "Test KYC"})
        ).json()["doc_id"]
        bulletins = (await c.get("/bulletins", headers=H)).json()
        assert [(b["doc_id"], b["title"], b["chunks"] > 0) for b in bulletins] == [(bid, "Test KYC", True)]

        run_id = (await c.post("/analyses", headers=H, json={"bulletin_id": bid})).json()["run_id"]
        await c.get(f"/analyses/{run_id}/stream", headers=H)
        runs = (await c.get("/analyses?limit=5", headers=H)).json()
        assert runs[0]["run_id"] == run_id
        assert runs[0]["bulletin_title"] == "Test KYC"
        assert runs[0]["status"] == "completed"
        assert runs[0]["summary"]["obligations"] == 2
        assert (await c.get("/analyses?limit=0", headers=H)).status_code == 422
