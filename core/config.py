"""Single source of truth for every tunable in RegWatch.

Values come from environment variables (or a local .env file). Nothing else in
the codebase hardcodes a URL, timeout, model name, threshold or TTL.
"""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="REGWATCH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- service ---
    environment: Literal["local", "test", "production"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True

    # --- backing services (DSNs are secrets: they may embed passwords) ---
    postgres_dsn: SecretStr = SecretStr("postgresql://regwatch:regwatch@localhost:5432/regwatch")
    redis_url: SecretStr = SecretStr("redis://localhost:6379/0")
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "regwatch_chunks"

    # --- timeouts (seconds) on every external call ---
    postgres_timeout_s: float = Field(default=3.0, gt=0)
    redis_timeout_s: float = Field(default=1.0, gt=0)
    qdrant_timeout_s: float = Field(default=5.0, gt=0)
    llm_timeout_s: float = Field(default=60.0, gt=0)
    postgres_pool_max_size: int = Field(default=10, ge=1)

    # --- models ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, gt=0)
    # BGE v1.5 recommends this instruction on queries (not passages) for retrieval.
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embedding_batch_size: int = Field(default=32, ge=1)
    embedding_max_retries: int = Field(default=3, ge=1)
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    model_device: str = "cpu"
    # false = don't load embedder/reranker: retrieval runs BM25-only with no rerank threshold.
    # Only for tests or hosts too small for the models; quality drops.
    load_models: bool = True

    # --- chunking ---
    # bge-small truncates at 512 tokens, so the default ceiling leaves room for the
    # title/section prefix that is prepended to every chunk before embedding.
    chunk_max_tokens: int = Field(default=450, ge=50)
    chunk_overlap_ratio: float = Field(default=0.12, ge=0, lt=0.5)
    bm25_k1: float = Field(default=1.2, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    bm25_avg_doc_len: float = Field(default=120.0, gt=0)

    # --- retrieval ---
    retrieval_candidates: int = Field(default=30, ge=1)  # per retriever, and fused list size
    rrf_k: int = Field(default=60, ge=1)
    rerank_top_k: int = Field(default=5, ge=1)
    # Cross-encoder logits; below this the clause is treated as "no affected policy".
    rerank_threshold: float = 0.0

    # --- LLM ---
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    llm_temperature: float = Field(default=0.1, ge=0, le=0.2)
    llm_max_output_tokens: int = Field(default=4096, ge=64)
    llm_max_retries: int = Field(default=3, ge=1)
    llm_backoff_base_s: float = Field(default=0.5, gt=0)
    llm_backoff_max_s: float = Field(default=8.0, gt=0)
    circuit_failure_threshold: int = Field(default=5, ge=1)
    circuit_cooldown_s: float = Field(default=30.0, gt=0)
    llm_context_budget_tokens: int = Field(default=12000, ge=500)
    llm_concurrency: int = Field(default=4, ge=1)

    # --- agents ---
    max_obligations: int = Field(default=30, ge=1)
    citation_min_chars: int = Field(default=12, ge=1)

    # --- cache ---
    cache_ttl_embedding_s: int = Field(default=7 * 24 * 3600, ge=1)
    cache_ttl_retrieval_s: int = Field(default=3600, ge=1)
    cache_ttl_llm_s: int = Field(default=24 * 3600, ge=1)
    redis_down_backoff_s: float = Field(default=10.0, ge=0)

    # --- API / security ---
    api_keys: Annotated[list[SecretStr], NoDecode] = Field(default_factory=list)
    rate_limit_requests: int = Field(default=60, ge=1)
    rate_limit_window_s: int = Field(default=60, ge=1)
    max_request_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    max_bulletin_chars: int = Field(default=400_000, ge=100)
    min_bulletin_chars: int = Field(default=200, ge=1)
    sse_poll_interval_s: float = Field(default=0.5, gt=0)

    # --- paths ---
    company_profile_path: str = "data/company_profile.md"

    @field_validator("api_keys", mode="before")
    @classmethod
    def _split_keys(cls, v: object) -> object:
        if isinstance(v, str):
            return [k.strip() for k in v.split(",") if k.strip()]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
