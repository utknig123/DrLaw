"""Retrieval pipeline orchestrator: parallel multi-signal retrieval → RRF
fusion → cross-encoder rerank → extractive context compression.

The three retrieval signals (dense vector search, BM25 lexical search,
knowledge-graph expansion) are independent of each other, so they run
concurrently on a small thread pool — wall-clock cost is roughly
max(stage times) instead of their sum. This is the practical way to get
"parallel retrieval" inside a synchronous Flask app without rewriting the
whole request path as async/ASGI.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor

from services.knowledge_graph import reciprocal_rank_fusion
from services.reranker import rerank as cross_encoder_rerank
from services.context_compression import compress_context

_NE_STATE_TERMS = ("nagaland", "bodoland", "bodo", "371a", "371f", "sikkim", "arunachal")
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="retrieval")


def _is_ne_query(query: str) -> bool:
    q = query.lower()
    return any(k in q for k in _NE_STATE_TERMS)


def _filter_irrelevant(chunks_by_id: dict, chunk_ids: list[str], ne_query: bool) -> list[str]:
    """Anti-hallucination guard: drop unrelated NE-state constitutional
    provisions unless the query is actually about those states."""
    if ne_query:
        return chunk_ids
    out = []
    for cid in chunk_ids:
        chunk = chunks_by_id.get(cid)
        if not chunk:
            continue
        text = chunk.get("text", "")
        if re.search(r"Article\s+371", text, re.I) or re.search(r"Bodoland|Nagaland Governor", text, re.I):
            continue
        out.append(cid)
    return out


def retrieve(
    query: str,
    query_embedding,
    chunks_by_id: dict,
    vector_store,
    bm25_index,
    knowledge_graph,
    top_k_fused: int = 24,
    top_k_final: int = 6,
    max_context_chars: int = 1400,
    embed_fn=None,
) -> tuple[str, list[dict], dict]:
    """Returns (context_string, citations, timing_breakdown_ms)."""
    timings = {}
    t0 = time.time()

    def _vector():
        hits = vector_store.search(query_embedding[0], top_k=top_k_fused)
        return [h["chunk_id"] for h in hits]

    def _bm25():
        return bm25_index.search(query, top_k=top_k_fused)

    def _graph():
        return knowledge_graph.expand_query(query, max_chunks=top_k_fused)

    futures = {
        "vector": _executor.submit(_vector),
        "bm25": _executor.submit(_bm25),
        "graph": _executor.submit(_graph),
    }
    results = {}
    for name, fut in futures.items():
        stage_start = time.time()
        try:
            results[name] = fut.result(timeout=10)
        except Exception as e:
            print(f"⚠️ Retrieval stage '{name}' failed: {e}")
            results[name] = []
        timings[f"{name}_ms"] = round((time.time() - stage_start) * 1000, 1)

    timings["retrieval_parallel_ms"] = round((time.time() - t0) * 1000, 1)

    # Vector signal weighted highest (semantic match), then lexical, then graph expansion.
    fused = reciprocal_rank_fusion(
        [results["vector"], results["bm25"], results["graph"]],
        weights=[1.4, 1.0, 0.8],
    )
    fused_ids = [cid for cid, _ in fused]

    ne_query = _is_ne_query(query)
    filtered_ids = _filter_irrelevant(chunks_by_id, fused_ids, ne_query)
    candidate_ids = (filtered_ids or fused_ids)[:top_k_fused]
    candidates = [dict(chunks_by_id[cid]) for cid in candidate_ids if cid in chunks_by_id]

    if not candidates:
        timings["total_retrieval_ms"] = round((time.time() - t0) * 1000, 1)
        return "No matching documents.", [], timings

    t_rerank = time.time()
    reranked = cross_encoder_rerank(query, candidates, top_k=top_k_final)
    timings["rerank_ms"] = round((time.time() - t_rerank) * 1000, 1)

    t_compress = time.time()
    context, citations = compress_context(query, reranked, max_chars=max_context_chars, embed_fn=embed_fn)
    timings["compress_ms"] = round((time.time() - t_compress) * 1000, 1)
    timings["total_retrieval_ms"] = round((time.time() - t0) * 1000, 1)

    return context, citations, timings
