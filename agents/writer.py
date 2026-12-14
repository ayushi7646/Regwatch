"""Agent 4 - Recommendation Writer.

Citation policy: every recommendation carries a bulletin quote and a policy quote. Both are
verified as substrings of their sources. If any fail, the obligation's recommendations are
regenerated ONCE with the failures listed. Quotes that still fail are dropped (set to null)
and the recommendation is flagged citation_verified=false. First-pass and final
verification rates are both reported: the first-pass rate is the honest model metric.
"""

from agents.citations import CitationStats, is_valid_evidence
from agents.deps import AgentDeps, NodeOutput, bounded_gather
from agents.prompts import REGENERATE_NOTE, SYSTEM_BASE, WRITER_TASK
from agents.schemas import RecommendationDraft, RecommendationOutput
from agents.state import PipelineState
from core.injection import wrap_untrusted

GAP_LABELS = ("PARTIAL_GAP", "FULL_GAP")


def _verify(
    draft: RecommendationDraft, ob: dict, clauses: dict[str, dict], min_chars: int, stats: CitationStats
) -> tuple[bool, bool]:
    clause = clauses[draft.chunk_id]
    b_ok = stats.record(
        is_valid_evidence(draft.bulletin_quote, ob["source_span"], min_chars),
        "recommendation_bulletin_quote",
        ob["source_chunk_id"],
        draft.bulletin_quote,
    )
    p_ok = stats.record(
        is_valid_evidence(draft.policy_quote, clause["text"], min_chars),
        "recommendation_policy_quote",
        draft.chunk_id,
        draft.policy_quote,
    )
    return b_ok, p_ok


async def write_recommendations(state: PipelineState, deps: AgentDeps) -> NodeOutput:
    s = deps.settings
    gaps_by_ob: dict[str, list[dict]] = {}
    for a in state.get("assessments", []):
        if a["label"] in GAP_LABELS:
            gaps_by_ob.setdefault(a["obligation_id"], []).append(a)
    obligations = {ob["obligation_id"]: ob for ob in state.get("obligations", [])}
    clause_text = {c["chunk_id"]: c for r in state.get("retrievals", {}).values() for c in r["candidates"]}

    async def write(ob_id: str, gaps: list[dict]):
        ob = obligations[ob_id]
        clauses = {g["chunk_id"]: clause_text[g["chunk_id"]] for g in gaps}
        gaps_text = "\n".join(
            wrap_untrusted(
                g["chunk_id"],
                f"chunk_id={g['chunk_id']} | {g['title']} | clause {g.get('clause') or '-'}\n"
                f"{clauses[g['chunk_id']]['text']}",
            )
            + f"\nLabel: {g['label']}. Analyst reasoning: {g['reasoning']}"
            for g in gaps
        )
        prompt = WRITER_TASK.format(
            obligation_id=ob_id,
            obligation_text=ob["text"],
            bulletin=wrap_untrusted(ob["source_chunk_id"], ob["source_span"]),
            gaps=gaps_text,
        )
        fallback = RecommendationOutput(recommendations=[])
        first = await deps.llm.generate_structured(RecommendationOutput, SYSTEM_BASE, prompt, fallback)
        return ob, clauses, prompt, first

    first_results = await bounded_gather(s.llm_concurrency, [write(k, v) for k, v in gaps_by_ob.items()])

    first_pass, final = CitationStats(), CitationStats()
    recommendations, calls, errors = [], [], []
    regenerated = 0
    for ob, clauses, prompt, res in first_results:
        calls.extend(res.calls)
        if res.fallback_used:
            errors.append(
                {
                    "stage": "write_recommendations",
                    "error_type": "llm_fallback",
                    "fatal": False,
                    "message": f"recommendations unavailable for {ob['obligation_id']}",
                    "details": res.errors,
                }
            )
            continue
        drafts = [d for d in res.value.recommendations if d.chunk_id in clauses]
        round_stats = CitationStats()
        checks = [_verify(d, ob, clauses, s.citation_min_chars, round_stats) for d in drafts]
        first_pass.merge(round_stats)

        if round_stats.failures:
            regenerated += 1
            note = REGENERATE_NOTE.format(
                failures="\n".join(f'- {f["kind"]}: "{f["quote"]}"' for f in round_stats.failures)
            )
            retry = await deps.llm.generate_structured(
                RecommendationOutput, SYSTEM_BASE, prompt + note, RecommendationOutput(recommendations=[])
            )
            calls.extend(retry.calls)
            if not retry.fallback_used:
                retry_drafts = [d for d in retry.value.recommendations if d.chunk_id in clauses]
                if retry_drafts:
                    drafts = retry_drafts
            round_stats = CitationStats()
            checks = [_verify(d, ob, clauses, s.citation_min_chars, round_stats) for d in drafts]
        final.merge(round_stats)

        for d, (b_ok, p_ok) in zip(drafts, checks, strict=True):
            clause = clauses[d.chunk_id]
            recommendations.append(
                {
                    "obligation_id": ob["obligation_id"],
                    "chunk_id": d.chunk_id,
                    "doc_id": clause["doc_id"],
                    "title": clause["title"],
                    "clause": clause.get("clause"),
                    "action": d.action,
                    "proposed_text": d.proposed_text,
                    "priority": d.priority,
                    "bulletin_quote": d.bulletin_quote if b_ok else None,
                    "policy_quote": d.policy_quote if p_ok else None,
                    "citation_verified": b_ok and p_ok,
                }
            )

    return NodeOutput(
        update={
            "recommendations": recommendations,
            "errors": errors,
            "citations": [
                {"stage": "write_recommendations_first_pass", **first_pass.as_dict()},
                {"stage": "write_recommendations_final", **final.as_dict()},
            ],
        },
        calls=calls,
        summary={
            "recommendations": len(recommendations),
            "regenerated": regenerated,
            "first_pass_citation_rate": first_pass.pass_rate,
            "final_citation_rate": final.pass_rate,
        },
    )
