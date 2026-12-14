"""Process-wide services and their lifecycle.

Startup never blocks on, or dies because of, a dependency: clients connect lazily, the
schema/collection/checkpoint tables are created on first need (ensure_ready), and the ML
models load in a background thread. Until the models are loaded, retrieval runs BM25-only.
"""

import asyncio
import hashlib

import httpx
import structlog

from agents.checkpoint import Checkpointer
from agents.deps import AgentDeps
from agents.events import PgEventSink
from agents.graph import build_graph
from agents.runner import AnalysisRunner, load_company_profile
from app.ratelimit import RateLimiter
from core.cache import Cache
from core.config import Settings
from core.db import apply_schema
from core.errors import DependencyUnavailableError
from core.resources import Resources
from ingestion.embedding import SentenceTransformerEmbedder
from ingestion.pipeline import Ingestor
from ingestion.store import IndexStore, ensure_collection
from llm.client import LLMClient
from llm.providers import GeminiProvider, GroqProvider
from llm.resilience import CircuitBreaker
from retrieval.bm25 import BM25Encoder
from retrieval.reranker import CrossEncoderReranker
from retrieval.retriever import HybridRetriever

log = structlog.get_logger("services")


def build_llm_client(settings: Settings, http: httpx.AsyncClient, cache: Cache) -> LLMClient | None:
    providers = []
    if settings.gemini_api_key:
        providers.append(
            GeminiProvider(
                http,
                settings.gemini_api_key.get_secret_value(),
                settings.gemini_model,
                settings.gemini_base_url,
                settings.llm_timeout_s,
            )
        )
    if settings.groq_api_key:
        providers.append(
            GroqProvider(
                http,
                settings.groq_api_key.get_secret_value(),
                settings.groq_model,
                settings.groq_base_url,
                settings.llm_timeout_s,
            )
        )
    if not providers:
        return None
    return LLMClient(
        [
            (p, CircuitBreaker(p.name, settings.circuit_failure_threshold, settings.circuit_cooldown_s))
            for p in providers
        ],
        settings,
        cache,
    )


class Services:
    def __init__(self, settings: Settings, resources: Resources) -> None:
        self.settings = settings
        self.resources = resources
        self.http = httpx.AsyncClient(limits=httpx.Limits(max_connections=20))
        self.cache = Cache(resources.redis, settings.redis_down_backoff_s)
        self.rate_limiter = RateLimiter(resources.redis, settings.rate_limit_requests, settings.rate_limit_window_s)
        self.api_key_digests = [hashlib.sha256(k.get_secret_value().encode()).digest() for k in settings.api_keys]
        self.bm25 = BM25Encoder(settings.bm25_k1, settings.bm25_b, settings.bm25_avg_doc_len)
        self.retriever = HybridRetriever(
            qdrant=resources.qdrant,
            pool=resources.pg_pool,
            settings=settings,
            bm25=self.bm25,
            embedder=None,
            reranker=None,
            cache=self.cache,
        )
        self.llm = build_llm_client(settings, self.http, self.cache)
        self.checkpointer = Checkpointer(
            settings.postgres_dsn.get_secret_value(),
            settings.postgres_pool_max_size,
            settings.postgres_timeout_s,
        )
        self.events = PgEventSink(resources.pg_pool)
        self.runner: AnalysisRunner | None = None
        self.models_status = "loading"
        self._ready = False
        self._lock = asyncio.Lock()
        self._model_task: asyncio.Task | None = None

    async def startup(self) -> None:
        await self.checkpointer.open()
        if not self.api_key_digests:
            log.warning("no_api_keys_configured_all_authenticated_endpoints_will_401")
        if self.llm is None:
            log.warning("no_llm_provider_configured_analyses_disabled")
        if self.settings.load_models:
            self._model_task = asyncio.create_task(self._load_models())
        else:
            self.models_status = "disabled"
        try:
            await self.ensure_ready()
        except DependencyUnavailableError as exc:
            log.warning("startup_dependencies_unavailable_will_retry_on_demand", detail=exc.public_message)

    async def _load_models(self) -> None:
        s = self.settings
        try:
            embedder = await asyncio.to_thread(
                SentenceTransformerEmbedder, s.embedding_model, s.model_device, s.embedding_query_prefix
            )
            self.retriever.embedder = embedder
            reranker = await asyncio.to_thread(CrossEncoderReranker, s.reranker_model, s.model_device)
            self.retriever.reranker = reranker
            self.models_status = "loaded"
            log.info("models_loaded", embedder=embedder.model_id, reranker=reranker.model_id)
        except Exception as exc:
            self.models_status = f"unavailable: {type(exc).__name__}"
            log.error(
                "model_loading_failed_retrieval_will_degrade",
                error_type=type(exc).__name__,
                error=str(exc)[:300],
            )

    async def ensure_ready(self) -> None:
        """Create schema, Qdrant collection and checkpoint tables once; raise 503-able errors otherwise."""
        if self._ready:
            return
        async with self._lock:
            if self._ready:
                return
            s = self.settings
            try:
                await asyncio.wait_for(apply_schema(self.resources.pg_pool), timeout=s.postgres_timeout_s * 3)
                await self.checkpointer.ensure_ready()
            except Exception as exc:
                raise DependencyUnavailableError("Postgres", type(exc).__name__) from exc
            try:
                await asyncio.wait_for(
                    ensure_collection(self.resources.qdrant, s.qdrant_collection, s.embedding_dim),
                    timeout=s.qdrant_timeout_s,
                )
            except Exception as exc:
                raise DependencyUnavailableError("Qdrant", type(exc).__name__) from exc
            if self.llm is not None:
                profile = load_company_profile(s.company_profile_path)
                deps = AgentDeps(self.resources.pg_pool, self.retriever, self.llm, self.events, s, profile)
                self.runner = AnalysisRunner(
                    build_graph(deps, self.checkpointer.saver), self.resources.pg_pool, self.events, profile
                )
            self._ready = True

    def ingestor(self) -> Ingestor:
        if self.retriever.embedder is None:
            raise DependencyUnavailableError("Embedding model", f"not available ({self.models_status})")
        return Ingestor(
            IndexStore(self.resources.pg_pool, self.resources.qdrant, self.settings.qdrant_collection),
            self.retriever.embedder,
            self.bm25,
            self.settings,
        )

    async def shutdown(self) -> None:
        if self._model_task:
            self._model_task.cancel()
        await self.http.aclose()
        await self.checkpointer.close()
        await self.resources.close()
