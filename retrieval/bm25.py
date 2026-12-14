"""BM25 as Qdrant sparse vectors.

Why not rank_bm25: it is an in-process index that must be rebuilt from Postgres on every
boot, does not share Qdrant's payload filters, and does not scale past one process.
Why not fastembed's Qdrant/bm25: same idea, but it pulls onnxruntime and downloads model
files at runtime. This encoder is the same scheme in ~50 lines and fully unit-testable:

* document side: per-term BM25 TF saturation  tf*(k1+1) / (tf + k1*(1 - b + b*dl/avgdl))
* query side:    1.0 per unique query term
* IDF:           computed by Qdrant at query time (sparse vector `modifier=IDF`), so it
                 always reflects the live corpus without re-encoding documents.

Term ids are a stable 31-bit hash of the stemmed token (no vocabulary to persist).
"""

import hashlib
import re
from collections import Counter

import snowballstemmer

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "other",
        "our",
        "she",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "under",
        "upon",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "will",
        "with",
        "within",
        "would",
        "you",
        "your",
        "shall",
    ]
)


class BM25Encoder:
    def __init__(self, k1: float, b: float, avg_doc_len: float) -> None:
        self.k1 = k1
        self.b = b
        self.avg_doc_len = avg_doc_len
        self._stemmer = snowballstemmer.stemmer("english")

    def tokenize(self, text: str) -> list[str]:
        tokens = [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
        return self._stemmer.stemWords(tokens)

    @staticmethod
    def term_id(token: str) -> int:
        return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big") & 0x7FFFFFFF

    def _to_sparse(self, weights: dict[int, float]) -> tuple[list[int], list[float]]:
        items = sorted(weights.items())
        return [i for i, _ in items], [w for _, w in items]

    def encode_document(self, text: str) -> tuple[list[int], list[float]]:
        tokens = self.tokenize(text)
        if not tokens:
            return [], []
        dl = len(tokens)
        norm = self.k1 * (1 - self.b + self.b * dl / self.avg_doc_len)
        weights: dict[int, float] = {}
        for token, tf in Counter(tokens).items():
            tid = self.term_id(token)
            weights[tid] = weights.get(tid, 0.0) + tf * (self.k1 + 1) / (tf + norm)
        return self._to_sparse(weights)

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        return self._to_sparse({self.term_id(t): 1.0 for t in set(self.tokenize(text))})
