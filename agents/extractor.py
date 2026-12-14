"""Agent 1 - Obligation Extractor.

Long bulletins are split into context-budgeted batches of chunks (map step). Each
obligation's source span must verify against the bulletin text, otherwise it is dropped
and reported: an obligation we cannot point to in the source is a hallucination risk.
"""

import json

import structlog

from agents.citations import CitationStats, is_verified_quote, normalize_for_match
from agents.deps import AgentDeps, NodeOutput, bounded_gather
from agents.prompts import EXTRACTOR_TASK, SYSTEM_BASE
from agents.schemas import ExtractionOutput
from agents.state import PipelineState
from core.injection import wrap_untrusted
from llm.context import estimate_tokens

log = structlog.get_logger("agents.extractor")

PROMPT_OVERHEAD_TOKENS = 1500  # system prompt + task text + schema


def _batches(chunks: list[dict], budget: int) -> list[list[dict]]:
    batches: list[list[dict]] = [[]]
    used = 0
    for c in chunks:
        cost = estimate_tokens(wrap_untrusted(c["chunk_id"], c["text"]))
        if batches[-1] and used + cost > budget:
            batches.append([])
            used = 0
        batches[-1].append(c)
        used += cost
    return batches


async def extract_obligations(state: PipelineState, deps: AgentDeps) -> NodeOutput:
    s = deps.settings
    rows = await deps.pool.fetch(
        "SELECT chunk_id, text, injection_flags FROM chunks WHERE doc_id = $1 ORDER BY seq",
        state["bulletin_id"],
    )
    if not rows:
        raise ValueError(f"bulletin {state['bulletin_id']} has no indexed chunks")
    chunks = [dict(r) for r in rows]
    flags = [
        {"source": "bulletin", "chunk_id": c["chunk_id"], **f} for c in chunks for f in json.loads(c["injection_flags"])
    ]

    batches = _batches(chunks, s.llm_context_budget_tokens - PROMPT_OVERHEAD_TOKENS)
    fallback = ExtractionOutput(obligations=[], insufficient_context=True)

    async def run_batch(batch: list[dict]):
        doc = "\n".join(wrap_untrusted(c["chunk_id"], c["text"]) for c in batch)
        prompt = EXTRACTOR_TASK.format(title=state["bulletin_title"], document=doc)
        return batch, await deps.llm.generate_structured(ExtractionOutput, SYSTEM_BASE, prompt, fallback)

    results = await bounded_gather(s.llm_concurrency, [run_batch(b) for b in batches])

    stats = CitationStats()
    calls, errors, obligations, dropped = [], [], [], []
    seen: set[str] = set()
    for batch, res in results:
        calls.extend(res.calls)
        if res.fallback_used:
            errors.append(
                {
                    "stage": "extract_obligations",
                    "error_type": "llm_fallback",
                    "fatal": False,
                    "message": f"extraction failed for chunks {batch[0]['chunk_id']}..{batch[-1]['chunk_id']}",
                    "details": res.errors,
                }
            )
        if res.value.insufficient_context and not res.fallback_used:
            errors.append(
                {
                    "stage": "extract_obligations",
                    "error_type": "insufficient_context",
                    "fatal": False,
                    "message": f"model could not extract obligations from chunks {batch[0]['chunk_id']}..",
                }
            )
        for ob in res.value.obligations:
            source = next(
                (c for c in batch if is_verified_quote(ob.source_span, c["text"], s.citation_min_chars)), None
            )
            ok = stats.record(source is not None, "obligation_source_span", state["bulletin_id"], ob.source_span)
            if not ok:
                dropped.append({**ob.model_dump(), "reason": "source_span not found verbatim in bulletin"})
                continue
            key = normalize_for_match(ob.text).lower()
            if key in seen:
                continue
            seen.add(key)
            obligations.append({**ob.model_dump(), "source_chunk_id": source["chunk_id"]})

    truncated = len(obligations) > s.max_obligations
    obligations = obligations[: s.max_obligations]
    for i, ob in enumerate(obligations, start=1):
        ob["obligation_id"] = f"OBL-{i:03d}"
    if dropped:
        log.warning("obligations_dropped_unverified_span", count=len(dropped))

    return NodeOutput(
        update={
            "obligations": obligations,
            "dropped_obligations": dropped,
            "obligations_truncated": truncated,
            "citations": [{"stage": "extract_obligations", **stats.as_dict()}],
            "errors": errors,
            "injection_flags": flags,
        },
        calls=calls,
        summary={
            "obligations": len(obligations),
            "dropped": len(dropped),
            "batches": len(batches),
            "truncated": truncated,
        },
    )
