import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import asyncpg
import structlog

from agents.events import EventSink
from agents.state import PipelineState
from core.config import Settings
from llm.client import CallRecord, LLMClient
from retrieval.retriever import HybridRetriever

log = structlog.get_logger("agents")


@dataclass
class AgentDeps:
    pool: asyncpg.Pool
    retriever: HybridRetriever
    llm: LLMClient
    events: EventSink
    settings: Settings
    company_profile: str


@dataclass
class NodeOutput:
    update: dict[str, Any]
    calls: list[CallRecord] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


NodeFn = Callable[[PipelineState, AgentDeps], Awaitable[NodeOutput]]


def usage_summary(calls: list[CallRecord]) -> dict[str, Any]:
    providers: dict[str, int] = {}
    for c in calls:
        if c.outcome == "ok":
            providers[c.provider] = providers.get(c.provider, 0) + 1
    return {
        "llm_calls": len(calls),
        "input_tokens": sum(c.input_tokens for c in calls),
        "output_tokens": sum(c.output_tokens for c in calls),
        "providers_served": providers,
        "cache_hits": sum(1 for c in calls if c.cached),
        "calls": [asdict(c) for c in calls],
    }


def guarded(stage: str, fn: NodeFn, deps: AgentDeps) -> Callable[[PipelineState], Awaitable[dict]]:
    """Wrap an agent: progress events, per-stage latency/token metrics, and error capture.
    An exception never escapes the node: it is recorded in state and the graph routes to
    the error handler, which finishes the run with a partial result."""

    async def node(state: PipelineState) -> dict:
        run_id = state["run_id"]
        await deps.events.emit(run_id, stage, "started")
        start = time.perf_counter()
        try:
            out = await fn(state, deps)
        except Exception as exc:
            latency = round((time.perf_counter() - start) * 1000, 1)
            log.exception("agent_failed", stage=stage, error_type=type(exc).__name__)
            await deps.events.emit(run_id, stage, "failed", {"error_type": type(exc).__name__})
            return {
                "failed_stage": stage,
                "errors": [
                    {
                        "stage": stage,
                        "error_type": type(exc).__name__,
                        "message": str(exc)[:500],
                        "fatal": True,
                    }
                ],
                "stage_metrics": [{"stage": stage, "status": "failed", "latency_ms": latency}],
            }
        latency = round((time.perf_counter() - start) * 1000, 1)
        metrics = {"stage": stage, "status": "ok", "latency_ms": latency, **usage_summary(out.calls)}
        log.info(
            "agent_completed",
            stage=stage,
            latency_ms=latency,
            **out.summary,
            llm_calls=metrics["llm_calls"],
            providers=metrics["providers_served"],
        )
        await deps.events.emit(run_id, stage, "completed", {"latency_ms": latency, **out.summary})
        return {**out.update, "stage_metrics": [metrics]}

    return node


async def bounded_gather(limit: int, coros: list[Awaitable[Any]]) -> list[Any]:
    sem = asyncio.Semaphore(limit)

    async def run(c: Awaitable[Any]) -> Any:
        async with sem:
            return await c

    return await asyncio.gather(*(run(c) for c in coros))
