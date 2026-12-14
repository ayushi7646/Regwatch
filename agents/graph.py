"""The four-agent LangGraph pipeline.

    START -> extract_obligations --(none)--------------------------------> finalize
                  |                                                         ^
                  v                                                         |
             retrieve_policies --(nothing above threshold)--> no_affected_policy
                  |
                  v
             analyse_impact --(no gaps)--------------------------------------^
                  |
                  v
             write_recommendations ------------------------------------------^

Any node failure -> handle_error -> finalize (partial result + error report).
"""

from collections.abc import Callable

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents.analyst import analyse_impact
from agents.citations import CitationStats
from agents.deps import AgentDeps, guarded
from agents.extractor import extract_obligations
from agents.retriever_agent import retrieve_policies
from agents.state import PipelineState
from agents.writer import GAP_LABELS, write_recommendations

VERDICT_ORDER = ("COMPLIANT", "PARTIAL_GAP", "FULL_GAP", "NOT_APPLICABLE")


def obligation_verdict(labels: list[str]) -> str:
    """An obligation is met if any clause fully meets it; otherwise the closest partial
    coverage wins; with no relevant clause at all it is NOT_APPLICABLE."""
    for v in VERDICT_ORDER:
        if v in labels:
            return v
    return "UNDETERMINED"


def _route(
    next_node: str, skip_to: str | None = None, skip_if: Callable[[PipelineState], bool] | None = None
) -> Callable[[PipelineState], str]:
    def route(state: PipelineState) -> str:
        if state.get("failed_stage"):
            return "handle_error"
        if skip_if is not None and skip_if(state):
            return skip_to  # type: ignore[return-value]
        return next_node

    return route


def _no_obligations(state: PipelineState) -> bool:
    return not state.get("obligations")


def _nothing_matched(state: PipelineState) -> bool:
    return len(state.get("unmatched", [])) == len(state.get("obligations", []))


def _no_gaps(state: PipelineState) -> bool:
    return not any(a["label"] in GAP_LABELS for a in state.get("assessments", []))


async def no_affected_policy(state: PipelineState) -> dict:
    """Explicit 'no affected policy found' outcome: report the best (rejected) score per
    obligation for transparency, but never present a below-threshold clause as a match."""
    return {"status": "no_affected_policy", "assessments": [], "recommendations": []}


async def handle_error(state: PipelineState) -> dict:
    return {"status": "partial"}


def build_result(state: PipelineState) -> dict:
    assessments = state.get("assessments", [])
    recs = state.get("recommendations", [])
    unmatched = set(state.get("unmatched", []))
    retrievals = state.get("retrievals", {})
    obligations = []
    for ob in state.get("obligations", []):
        oid = ob["obligation_id"]
        pairs = [a for a in assessments if a["obligation_id"] == oid]
        retrieval = retrievals.get(oid)
        if oid in unmatched:
            verdict = "NO_AFFECTED_POLICY"
        elif retrieval is None or not pairs:
            verdict = "UNDETERMINED"
        else:
            # Only assessments whose quotes verified may decide the verdict. If the only
            # COMPLIANT/gap labels rest on unverified evidence, a human must look.
            trusted = [a["label"] for a in pairs if a["citations_verified"] or a["label"] == "NOT_APPLICABLE"]
            verdict = obligation_verdict(trusted)
            if verdict in ("NOT_APPLICABLE", "UNDETERMINED") and any(
                not a["citations_verified"] and a["label"] != "NOT_APPLICABLE" for a in pairs
            ):
                verdict = "NEEDS_REVIEW"
        best_rejected = None
        if retrieval and retrieval["rejected"]:
            r = retrieval["rejected"][0]
            best_rejected = {"chunk_id": r["chunk_id"], "rerank_score": r["rerank_score"]}
        obligations.append(
            {
                "obligation_id": oid,
                "text": ob["text"],
                "source_span": ob["source_span"],
                "source_chunk_id": ob["source_chunk_id"],
                "effective_date": ob.get("effective_date"),
                "applicability": ob.get("applicability"),
                "verdict": verdict,
                "affected_clauses": pairs,
                "recommendations": [r for r in recs if r["obligation_id"] == oid],
                "retrieval": None
                if retrieval is None
                else {
                    "mode": retrieval["mode"],
                    "degraded": retrieval["degraded"],
                    "best_rejected": best_rejected,
                },
            }
        )

    total = CitationStats()
    for c in state.get("citations", []):
        if c["stage"] != "write_recommendations_first_pass":  # final pass supersedes first pass
            total.merge(CitationStats(c["checked"], c["verified"], c["failures"]))
    counts: dict[str, int] = {}
    for ob in obligations:
        counts[ob["verdict"]] = counts.get(ob["verdict"], 0) + 1
    return {
        "bulletin": {"doc_id": state.get("bulletin_id"), "title": state.get("bulletin_title")},
        "summary": {
            "obligations": len(obligations),
            "verdicts": counts,
            "recommendations": len(recs),
            "dropped_unverified_obligations": len(state.get("dropped_obligations", [])),
            "obligations_truncated": state.get("obligations_truncated", False),
        },
        "obligations": obligations,
        "dropped_obligations": state.get("dropped_obligations", []),
        "citation_verification": {"overall": total.as_dict(), "by_stage": state.get("citations", [])},
        "injection_flags": state.get("injection_flags", []),
        "errors": state.get("errors", []),
    }


async def finalize(state: PipelineState) -> dict:
    status = state.get("status") or "completed"
    if status == "completed" and any(e for e in state.get("errors", []) if not e.get("fatal")):
        status = "completed_with_warnings"
    return {"status": status, "result": {**build_result(state), "status": status}}


def build_graph(deps: AgentDeps, checkpointer: BaseCheckpointSaver | None) -> CompiledStateGraph:
    g = StateGraph(PipelineState)
    g.add_node("extract_obligations", guarded("extract_obligations", extract_obligations, deps))
    g.add_node("retrieve_policies", guarded("retrieve_policies", retrieve_policies, deps))
    g.add_node("analyse_impact", guarded("analyse_impact", analyse_impact, deps))
    g.add_node("write_recommendations", guarded("write_recommendations", write_recommendations, deps))
    g.add_node("no_affected_policy", no_affected_policy)
    g.add_node("handle_error", handle_error)
    g.add_node("finalize", finalize)

    g.add_edge(START, "extract_obligations")
    g.add_conditional_edges(
        "extract_obligations",
        _route("retrieve_policies", "finalize", _no_obligations),
        ["retrieve_policies", "finalize", "handle_error"],
    )
    g.add_conditional_edges(
        "retrieve_policies",
        _route("analyse_impact", "no_affected_policy", _nothing_matched),
        ["analyse_impact", "no_affected_policy", "handle_error"],
    )
    g.add_conditional_edges(
        "analyse_impact",
        _route("write_recommendations", "finalize", _no_gaps),
        ["write_recommendations", "finalize", "handle_error"],
    )
    g.add_conditional_edges("write_recommendations", _route("finalize"), ["finalize", "handle_error"])
    g.add_edge("no_affected_policy", "finalize")
    g.add_edge("handle_error", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
