"""Agent 3 - Impact Analyst: classify each obligation-clause pair, grounded only in the
retrieved clause text and the bulletin span. Quotes are verified; assessments that cite an
unknown chunk are discarded."""

import json

from agents.citations import CitationStats, is_valid_evidence
from agents.deps import AgentDeps, NodeOutput, bounded_gather
from agents.prompts import ANALYST_TASK, SYSTEM_BASE
from agents.schemas import ImpactOutput
from agents.state import PipelineState
from core.injection import wrap_untrusted
from llm.context import estimate_tokens, fit_to_budget

PROMPT_OVERHEAD_TOKENS = 2500


def render_clause(c: dict) -> str:
    header = f"chunk_id={c['chunk_id']} | {c['title']} | {c.get('section') or ''} | clause {c.get('clause') or '-'}"
    return wrap_untrusted(c["chunk_id"], f"{header}\n{c['text']}")


async def analyse_impact(state: PipelineState, deps: AgentDeps) -> NodeOutput:
    s = deps.settings
    unmatched = set(state.get("unmatched", []))
    todo = [ob for ob in state.get("obligations", []) if ob["obligation_id"] not in unmatched]

    candidate_ids = sorted(
        {c["chunk_id"] for ob in todo for c in state["retrievals"][ob["obligation_id"]]["candidates"]}
    )
    flag_rows = await deps.pool.fetch(
        "SELECT chunk_id, injection_flags FROM chunks WHERE chunk_id = ANY($1::text[])", candidate_ids
    )
    flags = [
        {"source": "policy", "chunk_id": r["chunk_id"], **f}
        for r in flag_rows
        for f in json.loads(r["injection_flags"])
    ]

    async def assess(ob: dict):
        candidates = state["retrievals"][ob["obligation_id"]]["candidates"]
        # Only this obligation's own source span: quotes from a sibling obligation in the same
        # chunk must not verify as evidence for this one.
        bulletin = wrap_untrusted(ob["source_chunk_id"], ob["source_span"])
        reserved = PROMPT_OVERHEAD_TOKENS + sum(map(estimate_tokens, (deps.company_profile, bulletin, ob["text"])))
        kept, dropped = fit_to_budget(candidates, render_clause, s.llm_context_budget_tokens, reserved)
        prompt = ANALYST_TASK.format(
            profile=deps.company_profile,
            obligation_id=ob["obligation_id"],
            obligation_text=ob["text"],
            bulletin=bulletin,
            clauses="\n".join(render_clause(c) for c in kept),
        )
        fallback = ImpactOutput(
            applies_to_company=True,
            applicability_reason="analysis unavailable",
            assessments=[],
            insufficient_context=True,
        )
        res = await deps.llm.generate_structured(ImpactOutput, SYSTEM_BASE, prompt, fallback)
        return ob, kept, dropped, res

    results = await bounded_gather(s.llm_concurrency, [assess(ob) for ob in todo])

    stats = CitationStats()
    assessments, calls, errors = [], [], []
    for ob, kept, dropped, res in results:
        calls.extend(res.calls)
        if res.fallback_used:
            errors.append(
                {
                    "stage": "analyse_impact",
                    "error_type": "llm_fallback",
                    "fatal": False,
                    "message": f"impact analysis unavailable for {ob['obligation_id']}",
                    "details": res.errors,
                }
            )
            continue
        if dropped:
            errors.append(
                {
                    "stage": "analyse_impact",
                    "error_type": "context_trimmed",
                    "fatal": False,
                    "message": f"{len(dropped)} lowest-ranked clauses trimmed for {ob['obligation_id']}",
                }
            )
        if res.value.insufficient_context:
            errors.append(
                {
                    "stage": "analyse_impact",
                    "error_type": "insufficient_context",
                    "fatal": False,
                    "message": f"{ob['obligation_id']}: the model reported the retrieved clauses are "
                    "insufficient to decide; treat this obligation's verdict with caution",
                }
            )
        by_id = {c["chunk_id"]: c for c in kept}
        for a in res.value.assessments:
            clause = by_id.get(a.chunk_id)
            if clause is None:  # model referenced a chunk it was not given
                errors.append(
                    {
                        "stage": "analyse_impact",
                        "error_type": "unknown_chunk_id",
                        "fatal": False,
                        "message": f"{ob['obligation_id']}: ignored assessment for unknown chunk {a.chunk_id[:60]}",
                    }
                )
                continue
            label = a.label if res.value.applies_to_company else "NOT_APPLICABLE"
            policy_ok = True
            if label != "NOT_APPLICABLE":
                policy_ok = stats.record(
                    is_valid_evidence(a.policy_quote, clause["text"], s.citation_min_chars),
                    "assessment_policy_quote",
                    a.chunk_id,
                    a.policy_quote,
                )
            bulletin_ok = stats.record(
                is_valid_evidence(a.bulletin_quote, ob["source_span"], s.citation_min_chars),
                "assessment_bulletin_quote",
                ob["source_chunk_id"],
                a.bulletin_quote,
            )
            assessments.append(
                {
                    "obligation_id": ob["obligation_id"],
                    "chunk_id": a.chunk_id,
                    "doc_id": clause["doc_id"],
                    "title": clause["title"],
                    "section": clause.get("section"),
                    "clause": clause.get("clause"),
                    "rerank_score": clause.get("rerank_score"),
                    "label": label,
                    "reasoning": a.reasoning,
                    "applies_to_company": res.value.applies_to_company,
                    "applicability_reason": res.value.applicability_reason,
                    "policy_quote": a.policy_quote if policy_ok else None,
                    "bulletin_quote": a.bulletin_quote if bulletin_ok else None,
                    "citations_verified": policy_ok and bulletin_ok,
                }
            )

    gaps = sum(1 for a in assessments if a["label"] in ("PARTIAL_GAP", "FULL_GAP"))
    return NodeOutput(
        update={
            "assessments": assessments,
            "errors": errors,
            "injection_flags": flags,
            "citations": [{"stage": "analyse_impact", **stats.as_dict()}],
        },
        calls=calls,
        summary={
            "obligations_analysed": len(todo),
            "pairs": len(assessments),
            "gaps": gaps,
            "citation_pass_rate": stats.pass_rate,
        },
    )
