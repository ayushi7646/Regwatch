"""Full LangGraph pipeline on real Postgres (state checkpoints, runs, events, audit) and
Qdrant's engine, with test-double models (hashing embedder, overlap reranker, scripted LLM).
These verify control flow and guarantees, not answer quality."""

import asyncio
import json
import uuid
from pathlib import Path

import pytest

from core.cache import Cache
from core.errors import DependencyUnavailableError
from retrieval.bm25 import BM25Encoder
from retrieval.retriever import HybridRetriever
from tests.conftest import needs_pg
from tests.fakes import HashingEmbedder, OverlapReranker, ScriptedLLM
from tests.integration.conftest import Env

pytestmark = [pytest.mark.integration, needs_pg]
DATA = Path(__file__).resolve().parents[2] / "data"


async def test_happy_path_produces_verified_recommendations(env: Env) -> None:
    out = await env.run(env.runner(ScriptedLLM()), "test-kyc-bulletin")
    res = out["result"]
    assert out["status"] == "completed"
    assert res["summary"]["obligations"] == 1
    ob = res["obligations"][0]
    assert ob["verdict"] == "FULL_GAP"
    top = ob["affected_clauses"][0]
    assert top["doc_id"] == "nw-kyc-policy"
    assert top["citations_verified"]
    rec = ob["recommendations"][0]
    assert rec["citation_verified"]
    assert rec["policy_quote"]
    assert rec["bulletin_quote"]
    assert res["citation_verification"]["overall"]["pass_rate"] == 1.0
    # observability: per-stage metrics, provider attribution, events, audit
    stages = [m["stage"] for m in out["metrics"]["stages"]]
    assert stages == ["extract_obligations", "retrieve_policies", "analyse_impact", "write_recommendations"]
    assert out["metrics"]["providers_served"] == {"scripted": 3}
    assert out["metrics"]["input_tokens"] > 0
    events = await env.pool.fetch("SELECT stage, status FROM run_events WHERE run_id=$1 ORDER BY id", out["run_id"])
    assert (events[0]["stage"], events[0]["status"]) == ("run", "started")
    assert (events[-1]["stage"], events[-1]["status"]) == ("run", "completed")
    audit = await env.pool.fetchrow("SELECT * FROM audit_log WHERE target=$1", out["run_id"])
    assert audit["actor"] == "test"
    assert json.loads(audit["summary"])["status"] == "completed"


async def test_no_match_path_never_invents_a_match(env: Env) -> None:
    out = await env.run(env.runner(ScriptedLLM()), "test-offtopic")
    res = out["result"]
    assert out["status"] == "no_affected_policy"
    assert res["obligations"][0]["verdict"] == "NO_AFFECTED_POLICY"
    assert res["obligations"][0]["affected_clauses"] == []
    assert res["summary"]["recommendations"] == 0
    stages = [m["stage"] for m in out["metrics"]["stages"]]
    assert "analyse_impact" not in stages  # routed around the analyst


async def test_malformed_llm_output_returns_safe_fallback(env: Env) -> None:
    llm = ScriptedLLM(malformed=True)
    out = await env.run(env.runner(llm), "test-kyc-bulletin")
    assert out["status"] == "completed_with_warnings"
    assert out["result"]["summary"]["obligations"] == 0
    assert any(e["error_type"] == "llm_fallback" for e in out["result"]["errors"])
    assert llm.calls == ["extract", "extract"]  # original + one repair attempt, then fallback


async def test_hallucinated_citation_is_regenerated_once(env: Env) -> None:
    out = await env.run(env.runner(ScriptedLLM(hallucinate_writer=1)), "test-kyc-bulletin")
    by_stage = {c["stage"]: c for c in out["result"]["citation_verification"]["by_stage"]}
    assert by_stage["write_recommendations_first_pass"]["pass_rate"] < 1.0
    assert by_stage["write_recommendations_final"]["pass_rate"] == 1.0
    assert out["result"]["obligations"][0]["recommendations"][0]["citation_verified"]


async def test_persistent_hallucination_is_dropped_and_flagged(env: Env) -> None:
    out = await env.run(env.runner(ScriptedLLM(hallucinate_writer=2)), "test-kyc-bulletin")
    rec = out["result"]["obligations"][0]["recommendations"][0]
    assert rec["citation_verified"] is False
    assert rec["policy_quote"] is None
    assert rec["bulletin_quote"] is not None  # the verified half is kept


async def test_not_applicable_when_company_out_of_scope(env: Env) -> None:
    out = await env.run(env.runner(ScriptedLLM(applies=False)), "test-kyc-bulletin")
    assert out["result"]["obligations"][0]["verdict"] == "NOT_APPLICABLE"
    assert out["result"]["summary"]["recommendations"] == 0


class _DownRetriever:
    async def retrieve(self, *_a: object, **_k: object) -> None:
        raise DependencyUnavailableError("Qdrant", "connection refused")


async def test_agent_failure_finishes_with_partial_result(env: Env) -> None:
    out = await env.run(env.runner(ScriptedLLM(), retriever=_DownRetriever()), "test-kyc-bulletin")  # type: ignore[arg-type]
    assert out["status"] == "partial"
    err = out["result"]["errors"][-1]
    assert err["stage"] == "retrieve_policies"
    assert err["error_type"] == "DependencyUnavailableError"
    assert err["fatal"]
    assert out["result"]["summary"]["obligations"] == 1  # extraction work is kept
    assert out["result"]["obligations"][0]["verdict"] == "UNDETERMINED"


class _BlockingRetriever:
    def __init__(self, inner: HybridRetriever) -> None:
        self.inner = inner
        self.release = asyncio.Event()
        self.entered = asyncio.Event()

    async def retrieve(self, *a: object, **k: object):
        self.entered.set()
        await self.release.wait()
        return await self.inner.retrieve(*a, **k)


async def test_crashed_run_resumes_from_postgres_checkpoint(env: Env) -> None:
    llm = ScriptedLLM()
    real = HybridRetriever(
        qdrant=env.qdrant,
        pool=env.pool,
        settings=env.s,
        bm25=BM25Encoder(env.s.bm25_k1, env.s.bm25_b, env.s.bm25_avg_doc_len),
        embedder=HashingEmbedder(),
        reranker=OverlapReranker(),
        cache=Cache(None, 1),
    )
    blocking = _BlockingRetriever(real)
    runner = env.runner(llm, retriever=blocking)  # type: ignore[arg-type]
    run_id = uuid.uuid4().hex
    await env.pool.execute(
        "INSERT INTO analysis_runs (run_id, bulletin_id, requested_by, status) VALUES ($1,$2,'t','queued')",
        run_id,
        "test-kyc-bulletin",
    )
    runner.start(run_id, "test-kyc-bulletin", "T", "r", "t")
    await blocking.entered.wait()
    runner._tasks[run_id].cancel()  # simulate the worker dying mid-retrieval
    await asyncio.sleep(0.05)

    view = await runner.checkpoint_view(run_id)
    assert view is not None
    assert view["obligations"] == 1
    assert view["next"] == ["retrieve_policies"]
    assert llm.calls == ["extract"]

    blocking.release.set()
    runner.resume(run_id, "t", "r2")
    await runner._tasks[run_id]
    row = await env.pool.fetchrow("SELECT status FROM analysis_runs WHERE run_id=$1", run_id)
    assert row["status"] == "completed"
    assert llm.calls == ["extract", "analyse", "write"]  # extraction NOT repeated on resume


TWO_OBLIGATIONS = """---
doc_id: test-two-obligations
title: Test Two Obligations
---
# Test KYC Directions

## 3. KYC

3.1 Regulated entities shall carry out periodic updation of KYC at least once every two years for high risk customers.
3.2 Regulated entities shall preserve KYC records for at least five years after the business relationship has ended.
"""
UPDATION = (
    "3.1 Regulated entities shall carry out periodic updation of KYC at least once every two years "
    "for high risk customers."
)


async def test_quote_from_sibling_obligation_in_same_chunk_is_rejected(env: Env, tmp_path: Path) -> None:
    """Both obligations come from ONE chunk. A bulletin quote must verify against the
    obligation's own source span, not merely somewhere in the shared chunk."""
    await env.ingest(tmp_path, "two.md", TWO_OBLIGATIONS, "bulletin")
    out = await env.run(env.runner(ScriptedLLM(analyst_bulletin_quote=UPDATION)), "test-two-obligations")
    obs = {("updation" if "updation" in o["text"] else "retention"): o for o in out["result"]["obligations"]}
    assert obs["updation"]["affected_clauses"][0]["citations_verified"] is True
    retention_pair = obs["retention"]["affected_clauses"][0]
    assert retention_pair["citations_verified"] is False  # 3.1 is not evidence for the 3.2 obligation
    assert retention_pair["bulletin_quote"] is None
