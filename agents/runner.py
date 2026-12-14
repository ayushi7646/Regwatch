"""Runs analyses in the background, persists results/metrics/audit records, and supports
resume (from the last Postgres checkpoint) and inspection of a run's checkpoint."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import asyncpg
import structlog
from langgraph.graph.state import CompiledStateGraph

from agents.events import EventSink

log = structlog.get_logger("agents.runner")


def load_company_profile(path: str) -> str:
    p = Path(path)
    return p.read_text(encoding="utf-8") if p.exists() else "No company profile provided."


def aggregate_metrics(stage_metrics: list[dict]) -> dict[str, Any]:
    providers: dict[str, int] = {}
    for m in stage_metrics:
        for p, n in m.get("providers_served", {}).items():
            providers[p] = providers.get(p, 0) + n
    return {
        "stages": [{k: v for k, v in m.items() if k != "calls"} for m in stage_metrics],
        "total_latency_ms": round(sum(m["latency_ms"] for m in stage_metrics), 1),
        "llm_calls": sum(m.get("llm_calls", 0) for m in stage_metrics),
        "input_tokens": sum(m.get("input_tokens", 0) for m in stage_metrics),
        "output_tokens": sum(m.get("output_tokens", 0) for m in stage_metrics),
        "providers_served": providers,
        "llm_call_log": [c for m in stage_metrics for c in m.get("calls", [])],
    }


class AnalysisRunner:
    def __init__(self, graph: CompiledStateGraph, pool: asyncpg.Pool, events: EventSink, company_profile: str) -> None:
        self.graph = graph
        self.pool = pool
        self.events = events
        self.company_profile = company_profile
        self._tasks: dict[str, asyncio.Task] = {}

    def is_active(self, run_id: str) -> bool:
        task = self._tasks.get(run_id)
        return task is not None and not task.done()

    def start(self, run_id: str, bulletin_id: str, bulletin_title: str, request_id: str, actor: str) -> None:
        initial = {
            "run_id": run_id,
            "request_id": request_id,
            "bulletin_id": bulletin_id,
            "bulletin_title": bulletin_title,
            "company_profile": self.company_profile,
        }
        self._spawn(run_id, initial, actor, request_id)

    def resume(self, run_id: str, actor: str, request_id: str) -> None:
        self._spawn(run_id, None, actor, request_id)  # None input = continue from last checkpoint

    def _spawn(self, run_id: str, initial: dict | None, actor: str, request_id: str) -> None:
        task = asyncio.create_task(self._run(run_id, initial, actor, request_id), name=f"analysis-{run_id}")
        self._tasks[run_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(run_id, None))

    async def _run(self, run_id: str, initial: dict | None, actor: str, request_id: str) -> None:
        structlog.contextvars.bind_contextvars(request_id=request_id, run_id=run_id)
        config = {"configurable": {"thread_id": run_id}, "recursion_limit": 25}
        await self.pool.execute("UPDATE analysis_runs SET status = 'running' WHERE run_id = $1", run_id)
        await self.events.emit(run_id, "run", "started", {"resumed": initial is None})
        try:
            final = await self.graph.ainvoke(initial, config=config)
            status = final.get("status", "completed")
            result = final.get("result", {})
            metrics = aggregate_metrics(final.get("stage_metrics", []))
            errors = final.get("errors", [])
        except Exception as exc:  # checkpointer/infra failure outside any node
            log.exception("analysis_crashed", error_type=type(exc).__name__)
            status, result, metrics = "failed", {}, {}
            errors = [
                {
                    "stage": "runner",
                    "error_type": type(exc).__name__,
                    "message": str(exc)[:500],
                    "fatal": True,
                }
            ]
        await self.pool.execute(
            """UPDATE analysis_runs SET status=$2, result=$3::jsonb, metrics=$4::jsonb, errors=$5::jsonb, finished_at=$6
               WHERE run_id=$1""",
            run_id,
            status,
            json.dumps(result, default=str),
            json.dumps(metrics, default=str),
            json.dumps(errors, default=str),
            datetime.now(UTC),
        )
        await self.pool.execute(
            """INSERT INTO audit_log (actor, action, target, summary, request_id)
               VALUES ($1, 'analysis_finished', $2, $3::jsonb, $4)""",
            actor,
            run_id,
            json.dumps({"status": status, **result.get("summary", {})}),
            request_id,
        )
        await self.events.emit(run_id, "run", status, {"summary": result.get("summary", {})})
        log.info("analysis_finished", status=status, llm_calls=metrics.get("llm_calls"))

    async def checkpoint_view(self, run_id: str) -> dict[str, Any] | None:
        snap = await self.graph.aget_state({"configurable": {"thread_id": run_id}})
        if not snap or not snap.values:
            return None
        values = snap.values
        return {
            "next": list(snap.next),
            "checkpoint_id": snap.config["configurable"].get("checkpoint_id"),
            "created_at": snap.created_at,
            "obligations": len(values.get("obligations", [])),
            "assessments": len(values.get("assessments", [])),
            "recommendations": len(values.get("recommendations", [])),
            "failed_stage": values.get("failed_stage"),
            "status": values.get("status"),
            "completed_stages": [m["stage"] for m in values.get("stage_metrics", [])],
        }
