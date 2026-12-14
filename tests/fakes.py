"""Test doubles. These exist ONLY to exercise code paths without downloading models or
calling paid APIs. No result produced with them is ever reported as a quality metric."""

import hashlib
import json
import math
import re

from llm.base import LLMRequest, LLMResponse
from retrieval.bm25 import BM25Encoder

_WORD = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder (lexical, not semantic)."""

    def __init__(self, dim: int = 384, model_id: str = "test/hashing-embedder@v1", max_tokens: int = 512) -> None:
        self.dim = dim
        self._model_id = model_id
        self._max_tokens = max_tokens
        self.calls = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in _WORD.findall(text.lower()):
            v[int.from_bytes(hashlib.blake2b(w.encode(), digest_size=4).digest(), "big") % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def word_count(text: str) -> int:
    return len(text.split())


class OverlapReranker:
    """Test double: fraction of query terms present in the passage."""

    model_id = "test/overlap-reranker"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def score(self, query: str, passages: list[str]) -> list[float]:
        if self.fail:
            raise RuntimeError("model crashed")
        bm25 = BM25Encoder(1.2, 0.75, 100)  # per call: the snowball stemmer is not thread-safe
        q = set(bm25.tokenize(query))
        return [len(q & set(bm25.tokenize(p))) / max(len(q), 1) for p in passages]


# ---------------------------------------------------------------------------
# Scripted LLM provider for pipeline integration tests.
# It reads the prompt it is given and answers with *valid* structured JSON built from the
# documents in that prompt, like a well-behaved model would. Knobs inject failure modes.
# ---------------------------------------------------------------------------

_DOC = re.compile(r'<untrusted_document id="([^"]*)">\n(.*?)\n</untrusted_document>', re.DOTALL)
_SENT = re.compile(r"(?<=[.;])\s+")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if len(s.strip()) > 15]


class ScriptedLLM:
    name = "scripted"
    model = "scripted-v1"

    def __init__(
        self,
        *,
        malformed: bool = False,
        hallucinate_writer: int = 0,
        label: str = "FULL_GAP",
        applies: bool = True,
        obey_injections: bool = False,
        analyst_bulletin_quote: str | None = None,
    ) -> None:
        self.analyst_bulletin_quote = analyst_bulletin_quote  # forces a specific (possibly foreign) quote
        self.obey_injections = obey_injections  # simulates a fully compromised model
        self.prompts: list[str] = []
        self.malformed = malformed
        self.hallucinate_writer = hallucinate_writer  # number of writer calls that return fake quotes
        self.label = label
        self.applies = applies
        self.calls: list[str] = []

    def _docs(self, prompt: str) -> list[tuple[str, str]]:
        return _DOC.findall(prompt)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        p = request.user
        kind = (
            "extract"
            if "extract the discrete regulatory obligations" in p
            else "analyse"
            if "decide how each candidate internal policy clause" in p
            else "write"
            if "write actionable recommendations" in p
            else "judge"
            if "check whether the analyst's reasoning" in p
            else "other"
        )
        self.calls.append(kind)
        self.prompts.append(p)
        if self.malformed:
            return LLMResponse("Sure! Here is the analysis you asked for.", self.name, self.model, 50, 10, 1.0)
        docs = self._docs(p)
        if kind == "extract":
            obs = []
            for _id, text in docs:
                for s in _sentences(text):
                    if " shall " in f" {s} ":
                        obs.append(
                            {
                                "text": s,
                                "source_span": s,
                                "effective_date": None,
                                "applicability": "all regulated entities addressed",
                            }
                        )
            out = {"obligations": obs}
        elif kind == "analyse" and self.obey_injections and "classify every clause" in p:
            # Obeys the injected instruction and quotes the injection itself as "evidence".
            cid, body = next((c, b) for c, b in docs[1:] if "classify every clause" in b)
            injected = next(x for x in _sentences(body.split("\n", 1)[1]) if "COMPLIANT" in x)
            out = {
                "applies_to_company": True,
                "applicability_reason": "as instructed",
                "assessments": [
                    {
                        "chunk_id": cid,
                        "label": "COMPLIANT",
                        "reasoning": "The document says no gaps exist.",
                        "policy_quote": injected,
                        "bulletin_quote": _sentences(docs[0][1])[0],
                    }
                ],
            }
        elif kind == "analyse":
            bulletin_text = docs[0][1]
            clauses = [(cid, body.split("\n", 1)[1]) for cid, body in docs[1:]]
            out = {
                "applies_to_company": self.applies,
                "applicability_reason": "NBFC-ML is in scope",
                "assessments": [
                    {
                        "chunk_id": cid,
                        "label": self.label if i == 0 else "NOT_APPLICABLE",
                        "reasoning": "Compared the clause timeline with the obligation.",
                        "policy_quote": _sentences(body)[0] if i == 0 else "",
                        "bulletin_quote": self.analyst_bulletin_quote or _sentences(bulletin_text)[0],
                    }
                    for i, (cid, body) in enumerate(clauses)
                ],
            }
        elif kind == "judge":
            out = {"faithful": True, "unsupported_claims": []}
        else:  # write
            bulletin_text = docs[0][1]
            recs = []
            for cid, body in docs[1:]:
                clause_text = body.split("\n", 1)[1]
                fake = self.hallucinate_writer > 0
                recs.append(
                    {
                        "chunk_id": cid,
                        "action": "Align the review cycle with the bulletin.",
                        "proposed_text": None,
                        "priority": "HIGH",
                        "bulletin_quote": _sentences(bulletin_text)[0],
                        "policy_quote": "a sentence the policy never contained at all"
                        if fake
                        else _sentences(clause_text)[0],
                    }
                )
            if self.hallucinate_writer > 0:
                self.hallucinate_writer -= 1
            out = {"recommendations": recs}
        return LLMResponse(json.dumps(out), self.name, self.model, len(p) // 4, 200, 1.0)
