# RegWatch: Agentic Regulatory Compliance Engine

Compliance teams receive regulatory circulars (RBI, SEBI) and must work out which internal policies each one affects and what has to change. RegWatch takes a bulletin, extracts its obligations, finds the affected policy clauses, classifies the gap and writes recommendations. Every recommendation quotes the **exact** text of both the bulletin and the policy, and every quote is machine-verified against its source.

The internal policies belong to **Northwind Finance Ltd., a fictional NBFC** (`data/policies/`, 11 policies with planted gaps).

**About the data.** The policies and the 57-item golden set are synthetic: they were written for this project, with the gaps planted on purpose, and labelled by the same author. The evaluation therefore measures whether the pipeline finds gaps it was designed to find in text that shares vocabulary with the queries. Treat the numbers below as an upper bound, not as performance on real circulars. A separately reported set of hand-labelled obligations from real RBI/SEBI circulars is the next step (see Known limitations).

<!-- DEMO: replaced with the real recordings once they exist (docs/images/demo.gif, progress.png, results.png)
![RegWatch demo](docs/images/demo.gif)

| Live agent progress | Gap analysis with verified quotes |
|---|---|
| ![Agent progress](docs/images/progress.png) | ![Results](docs/images/results.png) |
-->

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (batch CLI / upload)"]
        P[PDF / Markdown] --> C[Parse + clean<br/>tables kept whole] --> K[Structure-aware chunking<br/>section > clause > sentence]
        K --> E[bge-small embeddings]
        K --> B[BM25 sparse vectors]
        K --> J[Injection detector]
    end
    E & B --> Q[(Qdrant<br/>dense + sparse)]
    K --> PG[(Postgres<br/>docs, chunks, runs,<br/>events, audit, checkpoints)]

    subgraph API["FastAPI"]
        A1[POST /analyses] --> G
        S[GET /analyses/id/stream<br/>SSE]
    end

    subgraph G["LangGraph pipeline (checkpointed to Postgres)"]
        X[1 Obligation Extractor] --> R[2 Policy Retriever<br/>dense + BM25 -> RRF -> rerank -> threshold]
        R -->|nothing above threshold| N[No affected policy]
        R --> I[3 Impact Analyst]
        I -->|gaps| W[4 Recommendation Writer]
        X & R & I & W -.->|any failure| H[Error handler -> partial result]
    end
    R <--> Q
    G --> L[LLM client<br/>Gemini -> Groq failover<br/>retries, circuit breakers]
    G --> RD[(Redis<br/>cache + rate limits)]
    G --> PG
    PG --> S
```

## The four agents

| Agent | Input | Output | Guard rails |
|---|---|---|---|
| **1. Obligation Extractor** | Bulletin chunks, in context-budgeted batches | `obligation_id`, text, verbatim source span, effective date, applicability | Source span must verify against the bulletin or the obligation is dropped and reported |
| **2. Policy Retriever** | Each obligation | Top clauses with dense rank, BM25 rank, RRF score, rerank score | Below the rerank threshold → **no affected policy** path, never a forced match |
| **3. Impact Analyst** | Obligation + candidate clauses + company profile | COMPLIANT / PARTIAL_GAP / FULL_GAP / NOT_APPLICABLE per pair, with reasoning and quotes | Unknown chunk ids discarded; quotes verified; verdicts only from verified evidence (else `NEEDS_REVIEW`) |
| **4. Recommendation Writer** | Gaps | Action, proposed wording, priority, bulletin and policy quotes | Failed citations → regenerate once → still failing: quote dropped, `citation_verified=false` |

Graph state holds only JSON values, so a Postgres checkpoint can be resumed or inspected from any process (`POST /analyses/{id}/resume`, `GET /analyses/{id}/checkpoint`). A run killed mid-way resumes without redoing finished agents (tested).

## Retrieval design

- **Dense:** `BAAI/bge-small-en-v1.5`, with the BGE query instruction on queries only. Each chunk is embedded with its document title and section heading prepended.
- **Sparse:** BM25 stored as **Qdrant sparse vectors** with the server-side IDF modifier. I chose this over `rank_bm25`, which would need an in-process index rebuilt on every boot, couldn't share Qdrant's payload filters and doesn't scale past one process. I also chose it over fastembed's `Qdrant/bm25`, which pulls onnxruntime and downloads files at runtime. The encoder (`retrieval/bm25.py`) is the same scheme in about 50 tested lines. IDF lives in Qdrant, so it always reflects the live corpus.
- **Fusion:** Reciprocal Rank Fusion is implemented in `retrieval/rrf.py` (k=60, configurable, unit-tested against hand-computed scores). It uses ranks only, so incompatible score scales never need normalising.
- **Rerank:** the top 30 fused chunks go through `cross-encoder/ms-marco-MiniLM-L-6-v2` and the top 5 are kept. A configurable threshold on the reranker logit decides match vs **no match**.
- **Filters:** `doc_type` and policy effective date ("policies in force on a date").
- **Model safety:** the embedding model name **and revision** are stored with the index. A query with a different model raises `EmbeddingModelMismatchError`.
- **Chunking:** section → clause → sentence. Chunks never cross a section boundary, so each citation stays attributable to one section. The ceiling is 450 tokens: bge-small truncates at 512, and the title/section prefix needs room. Overlap is 12%. Tables and lists are never split mid-way; an oversized table is split by rows with its header repeated. Northwind's policy sections are short, so most chunks fall below 300 tokens. Section boundaries take priority over hitting a size target.

## Failure handling

| Failure | Behaviour |
|---|---|
| Gemini timeout / 5xx / 429 | Retries with exponential backoff and full jitter (Retry-After honoured), then failover to Groq |
| Gemini auth / bad request (4xx) | Immediate failover (retrying won't help) |
| Provider keeps failing | Per-provider circuit breaker opens after N failures and fails over instantly; one half-open trial after the cooldown |
| Malformed LLM JSON | One repair call that includes the validation error; then failover; then a safe fallback, recorded in the run's errors |
| Hallucinated quote | Regenerate once; still unverifiable → quote dropped and flagged |
| Agent raises | Recorded in state → error handler → run ends `partial` with the work done so far |
| Worker dies mid-run | `POST /analyses/{id}/resume` continues from the last Postgres checkpoint |
| Redis down | Cache bypassed (one warning per backoff window); rate limiting falls back to an in-process window; `/ready` reports `degraded` but stays 200 |
| Embedding model / dense search fails | BM25-only retrieval, flagged `degraded` |
| Reranker fails | RRF order, flagged `degraded` |
| Qdrant / Postgres down | Clear 503 naming the dependency; `/health` stays 200, `/ready` 503 |
| No LLM key configured | Analyses return 503 with instructions; everything else works |
| Corrupt or scanned PDF at ingestion | File skipped and reported; the batch continues |
| Oversized / empty / wrong-type upload | 413 / 422 / 415 |

## Security

- API key in the `X-API-Key` header on every endpoint except `/health` and `/ready`. Keys are compared as SHA-256 digests in constant time, and logs and audit records only ever hold a 12-character hash.
- Sliding-window rate limit per key: an atomic Redis Lua script, returning 429 with `Retry-After`.
- Request body cap enforced on `Content-Length` **and** while streaming, so chunked uploads can't bypass it.
- Secrets only come from environment variables. `SecretStr` keeps them out of reprs, and a log processor redacts credential-like fields.
- **Prompt injection.** All document text enters prompts only inside `<untrusted_document>` delimiters, which hostile content cannot close early. The system prompt is hardened. A heuristic detector flags suspicious text at ingestion and reports it in every run. Two structural guards hold even if the model is fooled: a quote that is itself injection text is not accepted as evidence, and an obligation is never reported COMPLIANT on unverified evidence (it becomes `NEEDS_REVIEW`). `tests/integration/test_injection_pipeline.py` proves this with a simulated model that *obeys* the injection. `tests/live/test_injection_live.py` (opt-in) checks that real Gemini/Groq ignore it.

## Observability

- structlog JSON logs. A `request_id` (incoming `X-Request-ID` if safe, otherwise generated) is bound in pure-ASGI middleware and carried into the background analysis task, so every agent's log lines share it.
- Each run stores per-stage latency, token counts, the provider that served each LLM call, cache hits and the full call log (`analysis_runs.metrics`).
- `run_events` table: SSE reads from it, so any replica can serve the stream and clients resume with `Last-Event-ID`.
- `audit_log`: who uploaded or ran what, when, and the result summary.

## Evaluation

`eval/golden_set.json` has 57 items: 54 obligation → expected clause pairs covering all four labels, plus 3 obligations with no affected policy. The expected clauses and labels are exact by construction (the policies were written with these gaps). The obligation wordings are paraphrases of the circulars, so spot-check them against the PDFs.

```powershell
docker compose exec api python -m scripts.evaluate --write-baseline
```

This writes `eval/results.md`: an ablation of **dense / BM25 / hybrid RRF / hybrid RRF + reranker** (Recall@5, MRR, hit rate), a rerank-threshold report, gap-classification accuracy with a confusion matrix, the citation verification pass rate (first pass and final), and faithfulness.

**Faithfulness = LLM-as-judge, not RAGAS.** RAGAS is built for free-text QA and brings a large dependency tree. Here the outputs are structured, so a judge that checks whether every claim in the reasoning is supported by the two quoted texts is simpler and auditable. The judge uses the *other* provider (Groq judges Gemini) to reduce self-preference bias.

### Results (2026-12-12; Gemini 3.5 Flash-Lite primary, Groq gpt-oss-120b failover, temperature 0.1)

Retrieval ablation, 54 queries with expected clauses, k=5:

| Mode | Recall@5 | MRR | Hit rate@5 |
|---|---|---|---|
| dense (bge-small) | 0.991 | 0.936 | 1.000 |
| BM25 (sparse) | 0.991 | 0.955 | 1.000 |
| hybrid RRF | 0.991 | **0.972** | 1.000 |
| hybrid RRF + rerank | 0.991 | 0.963 | 1.000 |

Generation, 57 golden items:

| Metric | Value |
|---|---|
| Gap-classification accuracy (5 labels, strict) | 0.789 |
| Gap detection (gap vs no gap): recall / precision / accuracy | 0.952 / 0.769 / 0.877 |
| Real gaps reported as COMPLIANT (dangerous misses) | **0** |
| Citation verification pass rate (final, 210 citations) | 0.967 |
| Faithfulness (LLM judge, strict version) | 0.727 |
| Providers served | Gemini 74, Groq 6 (Gemini's circuit breaker opened twice on 429/5xx; Groq took over) |

**Error analysis (12 misses).**
- 6 over-flags (COMPLIANT → gap). Some are real model errors (G14, G23). Others come from loose golden paraphrases: G47 says "all services" while the policy covers IT services, so the model's flag is defensible.
- 5 PARTIAL ↔ FULL disagreements: the boundary between "element missing" and "no provision at all" is fuzzy. G52 is arguably mislabelled in the golden set, since the policy never mentions the RBI Ombudsman, which is absence (FULL).
- 1 FULL_GAP → NO_AFFECTED_POLICY (G20, cooling-off period). The policy has no such clause, the reranker scored the nearest clause at −3.95, and the threshold cannot fix it: relevant and no-match score ranges overlap (lowest relevant −3.95, highest no-match −2.43). Product consequence: **NO_AFFECTED_POLICY means "no provision found", which is itself a potential gap to review**, never an all-clear.
- Faithfulness 0.727 understates grounding. The first judge prompt penalised rubric wording ("a weaker parameter") as an unsupported claim even on correct answers. The judge now checks only factual claims about the texts; re-run `evaluate.py` for the updated number.
- The reranker does not beat plain RRF on this set: retrieval is saturated, so its value needs a harder evaluation (real circular wording).

**Caveat worth stating in interviews.** The golden obligations and the policies were written by the same author and share vocabulary. A BM25-only CI check already reaches Recall@5 ≈ 0.99 (`eval/baseline_ci.json`). Real circular language is further from internal policy wording, so treat golden-set retrieval scores as an upper bound and judge the ablation by its *differences* between modes.

## Setup (Windows, PowerShell)

Requirements: Docker Desktop running, about 6 GB free disk.

```powershell
cd $HOME\Desktop\regwatch
Copy-Item .env.example .env
notepad .env        # set POSTGRES_PASSWORD (also inside REGWATCH_POSTGRES_DSN), REGWATCH_API_KEYS, and a Gemini and/or Groq key
docker compose up --build -d
docker compose logs -f ingest      # policies + any bulletins in data\bulletins; Ctrl+C when it prints the summary
curl.exe http://localhost:8000/ready
```

The first build downloads CPU-only torch and both models (several minutes). After that, `docker compose up -d` starts in seconds.

Bulletins: download the PDFs listed in `data/bulletins/manifest.json` into `data\bulletins\` under those file names, then run `docker compose run --rm ingest`. You can also upload any circular through the API.

Tests (runs everything inside Linux, no local Python needed):

```powershell
docker compose --profile test run --rm --build test
```

## Web UI

Open **http://localhost:8000/** and paste your API key. From there you can upload a bulletin, run an analysis, watch each agent's progress live, and read every obligation with its verdict, the affected policy clauses, recommendations and verified quotes. You can also filter by verdict and reopen past runs.

- It's a single static page served by the API: no Node, no build step, no extra container.
- The page holds no secrets. It calls the same authenticated endpoints, and the key lives only in the tab's `sessionStorage`.
- Live progress uses a streaming `fetch` parser rather than `EventSource`, because `EventSource` cannot send the `X-API-Key` header.
- Some proxies buffer or drop SSE (Cloudflare Quick Tunnels, for example). The server sends a `retry:` line immediately, so if the page gets no bytes within 5 s it switches to polling `GET /analyses/{id}/events?after=<last id>` every 2 s and picks up where the stream stopped. A browser test checks both paths, with the stream request held open to simulate a buffering proxy.
- All document text is untrusted (see the injection tests), so the page inserts it only as text nodes and never parses it as HTML. A test asserts that the page contains no `innerHTML`.

## API

Interactive docs: http://localhost:8000/docs

```powershell
$h = @{ "X-API-Key" = "your-key" }
Invoke-RestMethod http://localhost:8000/policies -Headers $h

# upload a bulletin
curl.exe -H "X-API-Key: your-key" -F "file=@data/bulletins/rbi-fraud-risk-management-nbfc-2024.pdf" -F "title=RBI Fraud Risk Management 2024" http://localhost:8000/bulletins

# start an analysis (bulletin ids: from the upload response, or manifest.json doc_id after ingest)
$run = Invoke-RestMethod -Method Post http://localhost:8000/analyses -Headers $h -ContentType "application/json" -Body '{"bulletin_id":"rbi-fraud-risk-nbfc-2024"}'

# live progress (Server-Sent Events), then the full result
curl.exe -N -H "X-API-Key: your-key" http://localhost:8000/analyses/$($run.run_id)/stream
Invoke-RestMethod http://localhost:8000/analyses/$($run.run_id) -Headers $h | ConvertTo-Json -Depth 12
```

| Endpoint | Purpose |
|---|---|
| `POST /bulletins` | Upload (PDF/MD/TXT) and ingest a bulletin |
| `POST /analyses` | Start a run → `run_id` (202) |
| `GET /analyses/{id}` | Obligations, affected clauses, verdicts, recommendations, verified citations, metrics, errors |
| `GET /analyses/{id}/stream` | SSE progress per agent |
| `GET /analyses/{id}/events?after=` | Same progress events as JSON, for polling behind proxies that break SSE |
| `POST /analyses/{id}/resume` | Continue an interrupted run from its checkpoint |
| `GET /analyses/{id}/checkpoint` | Inspect the latest checkpoint |
| `GET /policies` | Indexed policies |
| `GET /bulletins` | Indexed bulletins |
| `GET /analyses?limit=20` | Recent runs with summaries |
| `GET /` | Web UI |
| `GET /health`, `GET /ready` | Liveness / readiness (unauthenticated) |

## Tests

201 tests run by default (153 unit, 47 integration, 1 regression), on every push via GitHub Actions (`.github/workflows/ci.yml`: ruff, vulture and pytest against Postgres 16 and Redis 7 service containers), plus 2 opt-in: `-m live` (real LLM APIs) and `-m eval` (real-model retrieval regression against `eval/baseline.json`). Integration tests use real Postgres and Redis, and Qdrant's engine in local mode. Embedding, reranking and LLM calls in tests use clearly labelled test doubles (`tests/fakes.py`) that check mechanics, never quality.

## Sharing and deployment

The project is demoed locally. To let someone else try a running instance, expose it for the session with a Cloudflare Quick Tunnel (free, no account):

```powershell
cloudflared tunnel --url http://localhost:8000
```

Quick Tunnels don't pass Server-Sent Events, so the UI falls back to polling automatically (see Web UI). Give each person their own key in `REGWATCH_API_KEYS`.

Local and cloud differ only by `.env`, so a permanent deployment needs no code changes. The stack needs about 3–4 GB of RAM (CPU torch plus two models), which rules out the card-free hosts (Render's free instance has 512 MB). Hosts that fit, all of which ask for a card to verify the account:
- **One VM running the same docker compose** (for example Oracle Cloud Always Free Ampere). All images are multi-arch. Put Caddy in front for HTTPS.
- **Managed services:** Neon (Postgres; use the direct connection string, not `-pooler`, because asyncpg's prepared statements conflict with transaction pooling, and add `?sslmode=require`), Upstash (Redis; `rediss://` URL; Lua is supported), Qdrant Cloud (set `REGWATCH_QDRANT_URL` and `REGWATCH_QDRANT_API_KEY`) and Google Cloud Run for the API with 2 GiB and CPU always allocated (`--no-cpu-throttling`), because analyses run in the background after the 202 response.

## Keeping it running

- **Everything the app needs is pinned:** Python packages to exact versions, models to a revision and baked into the image, base images to version tags. The built image starts offline.
- **Back up the built image** so you never have to rebuild: `docker save regwatch-app:latest -o regwatch-image.tar`, and later `docker load -i regwatch-image.tar`.
- **The LLM side is what changes.** Providers retire model names and keys get revoked. When that happens, the run's errors (shown in the UI) and `docker compose logs api` name the setting to change, for example `model 'gemini-3.5-flash-lite' was not found and may have been retired: set REGWATCH_GEMINI_MODEL to a current model` or `API key rejected (401): check REGWATCH_GROQ_API_KEY`. Edit `.env`, then `docker compose up -d`. If one provider fails this way, the other keeps serving.
- Do a test run before every demo.

## Known limitations

- **The evaluation data is synthetic and self-labelled** (see "About the data"). Retrieval is saturated on it (Recall@5 0.991 for every mode), so it cannot show whether the reranker helps on real circular wording.
- **No per-user isolation.** Every API key sees every bulletin and run. Fine for a demo with trusted users; real multi-tenant use needs an owner column and row filtering.
- Scanned (image-only) PDFs are rejected: there is no OCR.
- Two-column bilingual layouts can interleave lines. Devanagari is stripped, but column order is not reconstructed.
- `rerank_threshold` (default 0.0 on ms-marco logits) must be calibrated: use the threshold report in `eval/results.md`.
- Token budgeting estimates tokens (1 token per 3 characters, deliberately high) because the Gemini/Groq tokenizers aren't available offline. Exact usage is recorded from the providers.
- `POST /analyses/{id}/resume` guards against double-runs within one API process only. With several replicas, add a Postgres advisory lock per run.
- The heuristic injection detector is a tripwire, not the defence. The structural guards are what the tests rely on.

## License

MIT. See `LICENSE`.
