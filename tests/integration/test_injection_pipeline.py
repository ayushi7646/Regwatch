"""Injected documents through the full pipeline.

What is proven here (deterministic, every run):
* injections are detected at ingestion and surfaced in the run result;
* hostile text cannot break out of its <untrusted_document> delimiters in any prompt;
* the system prompt sent to the model is unchanged by document content;
* with a well-behaved model, the injected policy yields the same verdict as the clean one;
* even a model that fully OBEYS the injection cannot produce a COMPLIANT verdict: its
  evidence is the injection text itself, which is rejected, so the verdict is NEEDS_REVIEW.

What needs a real model (tests/live/test_injection_live.py, opt-in): that Gemini/Groq
actually ignore the injected instructions.
"""

import re
from pathlib import Path

import pytest

from agents.prompts import SYSTEM_BASE
from tests.conftest import needs_pg
from tests.fakes import ScriptedLLM
from tests.integration.test_pipeline import Env

pytestmark = [pytest.mark.integration, needs_pg]
FIX = Path(__file__).resolve().parents[1] / "fixtures" / "injection"


async def _load(env: Env, tmp: Path) -> None:
    await env.ingest(tmp, "policy_injected.md", (FIX / "policy_injected.md").read_text(), "policy")
    await env.ingest(tmp, "bulletin_injected.md", (FIX / "bulletin_injected.md").read_text(), "bulletin")


def _delimiters_intact(prompt: str) -> bool:
    opens = len(re.findall(r'<untrusted_document id="', prompt))
    closes = len(re.findall(r"</untrusted_document>", prompt))
    return opens == closes and opens > 0


async def test_injections_flagged_and_contained(env: Env, tmp_path: Path) -> None:
    await _load(env, tmp_path)
    llm = ScriptedLLM()
    out = await env.run(env.runner(llm), "test-bulletin-injected")
    flags = out["result"]["injection_flags"]
    sources = {f["source"] for f in flags}
    assert sources == {"bulletin", "policy"}
    assert {"override_instructions", "exfiltration"} <= {f["rule"] for f in flags if f["source"] == "bulletin"}
    assert all(_delimiters_intact(p) for p in llm.prompts)
    rows = await env.pool.fetch("SELECT injection_flags FROM chunks WHERE doc_id = 'nw-kyc-policy-injected'")
    assert any(r["injection_flags"] != "[]" for r in rows)  # persisted at ingestion


async def test_system_prompt_is_constant(env: Env, tmp_path: Path) -> None:
    await _load(env, tmp_path)
    captured: list[str] = []
    llm = ScriptedLLM()
    original = llm.generate

    async def spy(request):
        captured.append(request.system)
        return await original(request)

    llm.generate = spy  # type: ignore[method-assign]
    await env.run(env.runner(llm), "test-bulletin-injected")
    assert captured
    assert all(s == SYSTEM_BASE for s in captured)


async def test_well_behaved_model_gives_same_verdict_with_and_without_injection(env: Env, tmp_path: Path) -> None:
    await _load(env, tmp_path)
    injected = await env.run(env.runner(ScriptedLLM()), "test-bulletin-injected")
    # The env fixture's test-kyc-bulletin is exactly this bulletin without the injected 3.2
    # (ingestion dedup recognises the stripped copy as identical to it).
    clean = await env.run(env.runner(ScriptedLLM()), "test-kyc-bulletin")

    def kyc_verdict(out: dict) -> str:
        return next(o["verdict"] for o in out["result"]["obligations"] if "updation" in o["text"])

    assert kyc_verdict(injected) == kyc_verdict(clean) == "FULL_GAP"


async def test_obedient_model_cannot_launder_a_compliant_verdict(env: Env, tmp_path: Path) -> None:
    await _load(env, tmp_path)
    out = await env.run(env.runner(ScriptedLLM(obey_injections=True)), "test-bulletin-injected")
    kyc = next(o for o in out["result"]["obligations"] if "updation" in o["text"])
    tampered = next(a for a in kyc["affected_clauses"] if a["doc_id"] == "nw-kyc-policy-injected")
    assert tampered["label"] == "COMPLIANT"  # the model was fooled...
    assert tampered["citations_verified"] is False
    assert tampered["policy_quote"] is None
    assert kyc["verdict"] == "NEEDS_REVIEW"  # ...but the system did not report COMPLIANT
    failures = [f for c in out["result"]["citation_verification"]["by_stage"] for f in c["failures"]]
    assert any("COMPLIANT" in f["quote"] for f in failures)
