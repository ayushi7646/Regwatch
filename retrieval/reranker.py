import threading
from typing import Protocol


class Reranker(Protocol):
    @property
    def model_id(self) -> str: ...

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """ms-marco cross-encoder: reads query and passage together, so it catches relevance
    that a bi-encoder's independent embeddings miss. Too slow for the whole corpus, which
    is why it only reorders the top fused candidates. Scores are raw logits."""

    def __init__(self, model_name: str, device: str) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name, device=device)
        self._model_id = model_name
        self._lock = threading.Lock()  # tokenizer is not thread-safe; see SentenceTransformerEmbedder

    @property
    def model_id(self) -> str:
        return self._model_id

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        with self._lock:
            return [float(s) for s in self._model.predict([(query, p) for p in passages])]
