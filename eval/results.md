# RegWatch evaluation results

Run: 2026-12-12T13:13:13+00:00

## Configuration

| Setting | Value |
|---|---|
| embedding_model | BAAI/bge-small-en-v1.5@5c38ec7c405e |
| reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| chunk_max_tokens | 450 |
| chunk_overlap_ratio | 0.12 |
| retrieval_candidates | 30 |
| rrf_k | 60 |
| rerank_top_k | 5 |
| rerank_threshold | 0.0 |
| gemini_model | gemini-3.5-flash-lite |
| groq_model | openai/gpt-oss-120b |
| temperature | 0.1 |
| golden_items | 57 |

## Retrieval ablation (golden set, k=5)

| Mode | Recall@5 | MRR | Hit rate@5 | Queries |
|---|---|---|---|---|
| dense | 0.991 | 0.936 | 1.000 | 54 |
| bm25 | 0.991 | 0.955 | 1.000 | 54 |
| hybrid | 0.991 | 0.972 | 1.000 | 54 |
| hybrid_rerank | 0.991 | 0.963 | 1.000 | 54 |

## Rerank threshold

Threshold 0.0: relevant above threshold 50/51, no-match items correctly below 3/3.
Top score, relevant items: {'n': 51, 'min': -3.949, 'median': 7.22, 'max': 10.423}; no-match items: {'n': 3, 'min': -8.191, 'median': -7.205, 'max': -2.425}.

## Generation

| Metric | Value |
|---|---|
| Gap-classification accuracy | 0.789 (n=57) |
| Citation verification pass rate (final) | 0.9667 (210 citations) |
| Writer citation pass rate (first pass, before regeneration) | 1.0 |
| Faithfulness (LLM judge) | 0.7273 (55 judged) |
| Providers served | {'gemini': 74, 'groq': 6} |

### Confusion (expected -> predicted)

| Pair | Count |
|---|---|
| COMPLIANT -> COMPLIANT | 24 |
| COMPLIANT -> FULL_GAP | 1 |
| COMPLIANT -> PARTIAL_GAP | 5 |
| FULL_GAP -> FULL_GAP | 5 |
| FULL_GAP -> NO_AFFECTED_POLICY | 1 |
| FULL_GAP -> PARTIAL_GAP | 2 |
| NOT_APPLICABLE -> NOT_APPLICABLE | 3 |
| NO_AFFECTED_POLICY -> NO_AFFECTED_POLICY | 3 |
| PARTIAL_GAP -> FULL_GAP | 3 |
| PARTIAL_GAP -> PARTIAL_GAP | 10 |

Per-item details: eval/results.json
