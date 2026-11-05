"""Cross-encoder reranking — precise relevance scoring over a small candidate set.

Runs locally on CPU (no API key/cost). Reranking ~20-30 short passages
takes tens of milliseconds, negligible next to the Groq round-trip, so
this buys real precision without adding meaningful latency.
"""
import os
import threading

RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

_model = None
_lock = threading.Lock()


def _load():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                backend = os.environ.get("RERANK_BACKEND", "auto").lower()
                if backend in ("auto", "fastembed"):
                    try:
                        from fastembed.rerank.cross_encoder import TextCrossEncoder
                        cache_dir = os.environ.get("FASTEMBED_CACHE_PATH") or None
                        print("Loading reranker via fastembed...")
                        rerank_kwargs = {"model_name": "Xenova/ms-marco-MiniLM-L-6-v2"}
                        if cache_dir:
                            rerank_kwargs["cache_dir"] = cache_dir
                        _model = ("fastembed", TextCrossEncoder(**rerank_kwargs))
                        return _model
                    except Exception as e:
                        if backend == "fastembed":
                            raise
                        print(f"fastembed reranker unavailable ({e}); trying sentence-transformers")
                from sentence_transformers import CrossEncoder
                print(f"Loading reranker model {RERANK_MODEL} (CPU)...")
                _model = ("st", CrossEncoder(RERANK_MODEL, device="cpu"))
    return _model


def rerank(query: str, candidates: list[dict], top_k: int = 6, text_key: str = "parent_text") -> list[dict]:
    """candidates: dicts with at least `text_key` (falls back to 'text').
    Returns the top_k candidates, each with a 'rerank_score' added, best first.
    Never raises — falls back to input order on any model failure."""
    if not candidates:
        return []
    try:
        kind, model = _load()
        docs = [c.get(text_key) or c.get("text", "") for c in candidates]
        if kind == "fastembed":
            raw = list(model.rerank(query, docs))
            scores = []
            for item in raw:
                scores.append(float(item.score if hasattr(item, "score") else item))
        else:
            pairs = [(query, doc) for doc in docs]
            scores = model.predict(pairs)
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)
        candidates.sort(key=lambda c: -c["rerank_score"])
        return candidates[:top_k]
    except Exception as e:
        print(f"⚠️ Reranker error, falling back to input order: {e}")
        return candidates[:top_k]
