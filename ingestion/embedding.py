"""Dense embeddings. The model is loaded lazily so that importing this module (and
running unit tests) never requires torch or a model download."""

import random
import threading
import time
from pathlib import Path
from typing import Protocol

import structlog

log = structlog.get_logger("embedding")


class Embedder(Protocol):
    @property
    def model_id(self) -> str:
        """Model name plus revision; stored with the index and checked at query time."""
        ...

    @property
    def max_tokens(self) -> int: ...

    def count_tokens(self, text: str) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, device: str, query_prefix: str) -> None:
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)
        # HF fast tokenizers are not safe under concurrent use from several threads
        # ("Already borrowed"); calls arrive via asyncio.to_thread, so serialise them.
        self._lock = threading.Lock()
        self._query_prefix = query_prefix
        try:  # the snapshot folder name is the exact model commit -> a real version id
            revision = Path(snapshot_download(model_name, local_files_only=True)).name[:12]
        except Exception:
            revision = "unknown"
        self._model_id = f"{model_name}@{revision}"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def max_tokens(self) -> int:
        return int(self._model.max_seq_length)

    def count_tokens(self, text: str) -> int:
        with self._lock:
            return len(self._model.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            return self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        with self._lock:
            return self._model.encode(self._query_prefix + text, normalize_embeddings=True).tolist()


def embed_in_batches(
    embedder: Embedder, texts: list[str], batch_size: int, max_retries: int, base_delay_s: float = 0.5
) -> list[list[float]]:
    """Embed with batching, exponential backoff + jitter per batch, and truncation logging."""
    for i, text in enumerate(texts):
        n = embedder.count_tokens(text)
        if n > embedder.max_tokens:
            log.warning("embedding_input_truncated", index=i, tokens=n, max_tokens=embedder.max_tokens)

    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        for attempt in range(1, max_retries + 1):
            try:
                vectors.extend(embedder.embed_documents(batch))
                break
            except Exception as exc:
                if attempt == max_retries:
                    raise
                delay = base_delay_s * 2 ** (attempt - 1) * (1 + random.random())  # noqa: S311 - jitter
                log.warning(
                    "embedding_batch_retry",
                    batch_start=start,
                    attempt=attempt,
                    error=type(exc).__name__,
                    delay_s=round(delay, 2),
                )
                time.sleep(delay)
    return vectors
