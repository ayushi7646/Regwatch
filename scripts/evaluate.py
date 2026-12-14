"""Evaluate RegWatch on the golden set with the REAL models, index and LLMs.

    python -m scripts.evaluate                    # everything
    python -m scripts.evaluate --skip-generation  # retrieval + ablation only (no LLM cost)
    python -m scripts.evaluate --write-baseline   # also store eval/baseline.json for regression tests

Prerequisites: policies ingested (python -m ingestion.cli --path data/policies --doc-type policy).

Reports
* Retrieval: Recall@5, MRR, hit rate for dense / BM25 / hybrid RRF / hybrid RRF + reranker
  (the ablation), plus how well the rerank threshold separates matches from non-matches.
* Generation: gap-classification accuracy (with confusion matrix), citation verification
  pass rate, and faithfulness.

Faithfulness = LLM-as-judge, not RAGAS. RAGAS brings a large dependency tree and its own
prompts tuned for free-text QA; here the outputs are structured assessments, so a judge that
checks "is every claim in this reasoning supported by these two quoted texts" is simpler,
transparent and auditable. To reduce self-preference bias the judge uses the OTHER provider
(Groq judges Gemini's work) when both keys are configured. Judges are imperfect: treat the
number as indicative and spot-check the per-item output in eval/results.json.
"""

import argparse
import asyncio
import json
import statistics
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import asyncpg
import httpx
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient

from agents.analyst import analyse_impact
from agents.citations import CitationStats
from agents.deps import AgentDeps
from agents.graph import build_result
from agents.prompts import SYSTEM_BASE
from agents.runner import load_company_profile
from agents.writer import write_recommendations
from app.services import build_llm_client
from core.cache import Cache
from core.config import Settings, get_settings
from core.injection import wrap_untrusted
from core.logging import configure_logging
from ingestion.embedding import SentenceTransformerEmbedder
from ingestion.store import check_embedding_model
from llm.client import LLMClient
from retrieval.bm25 import BM25Encoder
from retrieval.evaluation import GoldenItem, evaluate_retrieval, load_golden, ranked_top
from retrieval.reranker import CrossEncoderReranker
from retrieval.retriever import HybridRetriever, Mode

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "golden_set.json"


class JudgeVerdict(BaseModel):
    faithful: bool
    unsupported_claims: list[str]


JUDGE_TASK = """Task: check whether the analyst's reasoning is grounded in the two source texts.
Check only FACTUAL claims about what the texts say (numbers, periods, who must do what,
what is permitted or required). A factual claim is supported only if it can be verified from
the obligation text or the policy clause text below; outside knowledge does not count.
Do NOT count as unsupported: the classification itself, rubric wording such as "weaker
parameter", "missing element" or "contradicts", or treating "the Company" as the regulated
entity. Those are the analyst's judgement, not claims about the texts.

Obligation:
{obligation}

Policy clause:
{clause}

Analyst label: {label}
Analyst reasoning: {reasoning}

Return faithful=true only if every factual claim in the reasoning is supported, and list any
unsupported claims."""


class _NoEvents:
    async def emit(self, *_a: object, **_k: object) -> None:
        return None


async def threshold_report(retriever: HybridRetriever, items: list[GoldenItem], threshold: float) -> dict:
    """Does the rerank threshold separate 'has a relevant clause' from 'has none'?"""
    pos_scores, neg_scores, pos_pass, neg_pass = [], [], 0, 0
    for item in items:
        res = await retriever.retrieve(item.obligation, mode=Mode.HYBRID_RERANK)
        ranked = ranked_top(res.candidates, res.rejected, Mode.HYBRID_RERANK)
        top = ranked[0].rerank_score if ranked else float("-inf")
        if item.expected_label == "NO_AFFECTED_POLICY":
            neg_scores.append(top)
            neg_pass += top >= threshold
        elif item.expected_label != "NOT_APPLICABLE":
            pos_scores.append(top)
            pos_pass += top >= threshold

    def describe(xs: list[float]) -> dict:
        return (
            {
                "n": len(xs),
                "min": round(min(xs), 3),
                "median": round(statistics.median(xs), 3),
                "max": round(max(xs), 3),
            }
            if xs
            else {"n": 0}
        )

    return {
        "threshold": threshold,
        "top_score_relevant": describe(pos_scores),
        "top_score_no_match": describe(neg_scores),
        "relevant_above_threshold": f"{pos_pass}/{len(pos_scores)}",
        "no_match_correctly_below": f"{len(neg_scores) - neg_pass}/{len(neg_scores)}",
    }


async def generation_eval(
    retriever: HybridRetriever,
    llm: LLMClient,
    judge: LLMClient,
    pool: asyncpg.Pool,
    settings: Settings,
    items: list[GoldenItem],
) -> dict:
    deps = AgentDeps(pool, retriever, llm, _NoEvents(), settings, load_company_profile(settings.company_profile_path))
    confusion: Counter[tuple[str, str]] = Counter()
    stats = CitationStats()
    first_pass = CitationStats()
    judged, faithful, per_item, providers = 0, 0, [], Counter()

    for item in items:
        ob = {
            "obligation_id": "OBL-001",
            "text": item.obligation,
            "source_span": item.obligation,
            "source_chunk_id": f"golden:{item.id}",
        }
        res = await retriever.retrieve(item.obligation, mode=Mode.HYBRID_RERANK)
        state = {
            "bulletin_id": "golden",
            "bulletin_title": "golden",
            "obligations": [ob],
            "retrievals": {"OBL-001": res.to_dict()},
            "unmatched": [] if res.matched else ["OBL-001"],
        }
        if res.matched:
            analysed = await analyse_impact(state, deps)  # type: ignore[arg-type]
            state.update(analysed.update)
            written = await write_recommendations(state, deps)  # type: ignore[arg-type]
            state["citations"] = analysed.update["citations"] + written.update["citations"]
            state["recommendations"] = written.update["recommendations"]
            for c in analysed.calls + written.calls:
                if c.outcome == "ok":
                    providers[c.provider] += 1
        result = build_result(state)  # type: ignore[arg-type]
        verdict = result["obligations"][0]["verdict"]
        confusion[(item.expected_label, verdict)] += 1
        for c in result["citation_verification"]["by_stage"]:
            target = first_pass if c["stage"] == "write_recommendations_first_pass" else stats
            target.merge(CitationStats(c["checked"], c["verified"], c["failures"]))

        clause_text = {c.chunk_id: c.text for c in res.candidates}
        judgements = []
        for a in result["obligations"][0]["affected_clauses"]:
            if a["label"] == "NOT_APPLICABLE":
                continue
            prompt = JUDGE_TASK.format(
                obligation=wrap_untrusted("obligation", item.obligation),
                clause=wrap_untrusted(a["chunk_id"], clause_text[a["chunk_id"]]),
                label=a["label"],
                reasoning=a["reasoning"],
            )
            j = await judge.generate_structured(
                JudgeVerdict,
                SYSTEM_BASE,
                prompt,
                JudgeVerdict(faithful=False, unsupported_claims=["judge unavailable"]),
            )
            if not j.fallback_used:
                judged += 1
                faithful += j.value.faithful
            judgements.append({"chunk_id": a["chunk_id"], **j.value.model_dump()})
        per_item.append(
            {
                "id": item.id,
                "expected": item.expected_label,
                "verdict": verdict,
                "correct": verdict == item.expected_label,
                "judgements": judgements,
            }
        )
        print(f"  {item.id}: expected {item.expected_label:<18} got {verdict}", flush=True)

    correct = sum(n for (e, v), n in confusion.items() if e == v)
    total = sum(confusion.values())
    gap_labels = {"PARTIAL_GAP", "FULL_GAP"}
    tp = sum(n for (e, v), n in confusion.items() if e in gap_labels and v in gap_labels)
    fn = sum(n for (e, v), n in confusion.items() if e in gap_labels and v not in gap_labels)
    fp = sum(n for (e, v), n in confusion.items() if e not in gap_labels and v in gap_labels)
    # The costly error in compliance: a real gap reported as compliant.
    dangerous = sum(n for (e, v), n in confusion.items() if e in gap_labels and v == "COMPLIANT")
    return {
        "gap_accuracy": round(correct / total, 4),
        "gap_detection_recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "gap_detection_precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "gap_detection_accuracy": round((total - fn - fp) / total, 4),
        "gaps_reported_compliant": dangerous,
        "n": total,
        "confusion": {f"{e} -> {v}": n for (e, v), n in sorted(confusion.items())},
        "citation_pass_rate_final": stats.pass_rate,
        "citations_checked": stats.checked,
        "citation_pass_rate_writer_first_pass": first_pass.pass_rate,
        "faithfulness": round(faithful / judged, 4) if judged else None,
        "judged_assessments": judged,
        "providers_served": dict(providers),
        "items": per_item,
    }


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    lines = [
        "# RegWatch evaluation results\n",
        f"Run: {report['date']}\n",
        "## Configuration\n",
        "| Setting | Value |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in cfg.items()]
    lines += [
        "\n## Retrieval ablation (golden set, k=5)\n",
        "| Mode | Recall@5 | MRR | Hit rate@5 | Queries |",
        "|---|---|---|---|---|",
    ]
    for r in report["retrieval"]:
        lines.append(f"| {r['mode']} | {r['recall@5']:.3f} | {r['mrr']:.3f} | {r['hit_rate@5']:.3f} | {r['n']} |")
    t = report["threshold"]
    lines += [
        "\n## Rerank threshold\n",
        f"Threshold {t['threshold']}: relevant above threshold "
        f"{t['relevant_above_threshold']}, no-match items correctly below {t['no_match_correctly_below']}.",
        f"Top score, relevant items: {t['top_score_relevant']}; no-match items: {t['top_score_no_match']}.",
    ]
    g = report.get("generation")
    if g:
        lines += [
            "\n## Generation\n",
            "| Metric | Value |",
            "|---|---|",
            f"| Gap-classification accuracy | {g['gap_accuracy']:.3f} (n={g['n']}) |",
            f"| Gap detection (gap vs no gap): recall / precision / accuracy | {g['gap_detection_recall']} / "
            f"{g['gap_detection_precision']} / {g['gap_detection_accuracy']} |",
            f"| Real gaps reported as COMPLIANT (dangerous misses) | {g['gaps_reported_compliant']} |",
            f"| Citation verification pass rate (final) | {g['citation_pass_rate_final']} "
            f"({g['citations_checked']} citations) |",
            f"| Writer citation pass rate (first pass, before regeneration) "
            f"| {g['citation_pass_rate_writer_first_pass']} |",
            f"| Faithfulness (LLM judge) | {g['faithfulness']} ({g['judged_assessments']} judged) |",
            f"| Providers served | {g['providers_served']} |",
            "\n### Confusion (expected -> predicted)\n",
            "| Pair | Count |",
            "|---|---|",
        ]
        lines += [f"| {k} | {v} |" for k, v in g["confusion"].items()]
    else:
        lines.append("\n## Generation\n\nSkipped (no LLM provider configured or --skip-generation).")
    lines.append("\nPer-item details: eval/results.json")
    return "\n".join(lines) + "\n"


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging("WARNING", json_logs=False)
    items = load_golden(GOLDEN)
    pool = await asyncpg.create_pool(settings.postgres_dsn.get_secret_value())
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    qdrant = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=api_key,
        timeout=int(settings.qdrant_timeout_s),
        check_compatibility=False,
    )
    try:
        print("Loading models...", flush=True)
        embedder = SentenceTransformerEmbedder(
            settings.embedding_model, settings.model_device, settings.embedding_query_prefix
        )
        reranker = CrossEncoderReranker(settings.reranker_model, settings.model_device)
        await check_embedding_model(pool, embedder.model_id)
        if not await pool.fetchval("SELECT count(*) FROM chunks WHERE doc_type = 'policy'"):
            print("No policy chunks indexed. Run: python -m ingestion.cli --path data/policies --doc-type policy")
            return 1
        retriever = HybridRetriever(
            qdrant=qdrant,
            pool=pool,
            settings=settings,
            bm25=BM25Encoder(settings.bm25_k1, settings.bm25_b, settings.bm25_avg_doc_len),
            embedder=embedder,
            reranker=reranker,
            cache=Cache(None, 1),
        )
        retrieval = []
        for mode in (Mode.DENSE, Mode.BM25, Mode.HYBRID, Mode.HYBRID_RERANK):
            r = await evaluate_retrieval(retriever, items, mode, k=5)
            retrieval.append(r)
            print(f"{mode.value:14} recall@5={r['recall@5']:.3f} mrr={r['mrr']:.3f} hit@5={r['hit_rate@5']:.3f}")
        threshold = await threshold_report(retriever, items, settings.rerank_threshold)

        report: dict = {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "config": {
                "embedding_model": embedder.model_id,
                "reranker": settings.reranker_model,
                "chunk_max_tokens": settings.chunk_max_tokens,
                "chunk_overlap_ratio": settings.chunk_overlap_ratio,
                "retrieval_candidates": settings.retrieval_candidates,
                "rrf_k": settings.rrf_k,
                "rerank_top_k": settings.rerank_top_k,
                "rerank_threshold": settings.rerank_threshold,
                "gemini_model": settings.gemini_model,
                "groq_model": settings.groq_model,
                "temperature": settings.llm_temperature,
                "golden_items": len(items),
            },
            "retrieval": retrieval,
            "threshold": threshold,
            "generation": None,
        }

        async with httpx.AsyncClient() as http:
            llm = build_llm_client(settings, http, Cache(None, 1))
            if llm is not None and not args.skip_generation:
                judge = LLMClient(list(reversed(llm.providers)), settings, Cache(None, 1))
                print("Running agents on the golden set (this calls the LLM APIs)...", flush=True)
                report["generation"] = await generation_eval(retriever, llm, judge, pool, settings, items)
    finally:
        await pool.close()
        await qdrant.close()

    out = ROOT / "eval"
    (out / "results.json").write_text(json.dumps(report, indent=2, default=str))
    (out / "results.md").write_text(render_markdown(report))
    if args.write_baseline:
        baseline = {r["mode"]: {"recall@5": r["recall@5"], "mrr": r["mrr"]} for r in retrieval}
        (out / "baseline.json").write_text(json.dumps({"date": report["date"], **baseline}, indent=2))
    print(f"\nWrote {out / 'results.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
