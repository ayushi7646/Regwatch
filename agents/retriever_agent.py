"""Agent 2 - Policy Retriever: hybrid retrieval per obligation. Obligations whose best
reranked clause is below the threshold are listed as unmatched instead of being forced
onto a weak match."""

from agents.deps import AgentDeps, NodeOutput, bounded_gather
from agents.state import PipelineState
from retrieval.retriever import Filters


async def retrieve_policies(state: PipelineState, deps: AgentDeps) -> NodeOutput:
    obligations = state.get("obligations", [])
    results = await bounded_gather(
        deps.settings.llm_concurrency,
        [deps.retriever.retrieve(ob["text"], Filters(doc_type="policy")) for ob in obligations],
    )
    retrievals = {ob["obligation_id"]: r.to_dict() for ob, r in zip(obligations, results, strict=True)}
    unmatched = [ob["obligation_id"] for ob, r in zip(obligations, results, strict=True) if not r.matched]
    degraded = sorted({reason for r in results for reason in r.degradation_reasons})
    errors = []
    if degraded:
        errors.append(
            {
                "stage": "retrieve_policies",
                "error_type": "retrieval_degraded",
                "fatal": False,
                "message": "retrieval ran in degraded mode",
                "details": degraded,
            }
        )
    return NodeOutput(
        update={"retrievals": retrievals, "unmatched": unmatched, "errors": errors},
        summary={
            "obligations": len(obligations),
            "matched": len(obligations) - len(unmatched),
            "unmatched": len(unmatched),
            "degraded": bool(degraded),
        },
    )
