"""Redis-backed semantic cache for first-turn legal answers.

Two lookup paths:
  1. Exact match — hash of (normalized question, language) → instant hit for
     literally repeated questions (very common for an FAQ-shaped legal chatbot).
  2. Semantic match — cosine similarity against a capped set of recently
     cached query embeddings → hit for differently-worded but equivalent
     questions ("can my landlord evict me without notice" vs "landlord
     trying to evict without any notice, what now").

Only used for the *first* message in a conversation (no prior history) —
follow-ups are context-dependent and must never be served from cache.

Fails open: if Redis is unreachable, caching is silently disabled (logged
once) rather than breaking the request path. This module must never be the
reason a chat request fails.
"""
import hashlib
import json
import os
import time

CACHE_TTL_SECONDS = int(os.environ.get("CACHE_TTL_SECONDS", str(12 * 3600)))
CACHE_SIMILARITY_THRESHOLD = float(os.environ.get("CACHE_SIMILARITY_THRESHOLD", "0.93"))
CACHE_MAX_ENTRIES = int(os.environ.get("CACHE_MAX_ENTRIES", "500"))

_ANSWER_KEY = "drlaw:cache:answer:{}"
_EMB_KEY = "drlaw:cache:emb:{}"
_ORDER_KEY = "drlaw:cache:order"


def _normalize(question: str, language: str) -> str:
    return f"{language}:{' '.join((question or '').lower().split())}"


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def _cosine(a, b) -> float:
    import numpy as np
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(a.dot(b) / denom)


class SemanticCache:
    def __init__(self, redis_url: str | None = None):
        self.redis_url = redis_url or os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        self.enabled = False
        self._client = None
        self._warned = False
        self._connect()

    def _connect(self):
        try:
            import redis
            client = redis.from_url(self.redis_url, socket_connect_timeout=1.5, socket_timeout=1.5, decode_responses=True)
            client.ping()
            self._client = client
            self.enabled = True
            print(f"✅ Semantic cache connected ({self.redis_url})")
        except Exception as e:
            self.enabled = False
            self._client = None
            print(f"ℹ️ Semantic cache disabled (Redis unavailable: {e}). Continuing without caching.")

    def _safe(self, fn, default=None):
        if not self.enabled:
            return default
        try:
            return fn()
        except Exception as e:
            if not self._warned:
                print(f"⚠️ Semantic cache error, disabling for this process: {e}")
                self._warned = True
            self.enabled = False
            return default

    def get(self, question: str, language: str, query_embedding=None) -> dict | None:
        if not self.enabled:
            return None

        exact_key = _hash(_normalize(question, language))

        def _exact():
            raw = self._client.get(_ANSWER_KEY.format(exact_key))
            return json.loads(raw) if raw else None

        hit = self._safe(_exact)
        if hit:
            hit["cache_type"] = "exact"
            return hit

        if query_embedding is None:
            return None

        def _semantic():
            order = self._client.lrange(_ORDER_KEY, 0, CACHE_MAX_ENTRIES)
            best_key, best_sim = None, 0.0
            for key in order:
                raw_emb = self._client.get(_EMB_KEY.format(key))
                if not raw_emb:
                    continue
                cached_vec = json.loads(raw_emb)
                sim = _cosine(query_embedding, cached_vec)
                if sim > best_sim:
                    best_sim, best_key = sim, key
            if best_key and best_sim >= CACHE_SIMILARITY_THRESHOLD:
                raw = self._client.get(_ANSWER_KEY.format(best_key))
                if raw:
                    entry = json.loads(raw)
                    entry["cache_type"] = "semantic"
                    entry["similarity"] = round(best_sim, 4)
                    return entry
            return None

        return self._safe(_semantic)

    def set(self, question: str, language: str, answer: str, meta: dict, query_embedding=None):
        if not self.enabled:
            return
        key = _hash(_normalize(question, language))
        entry = json.dumps({"answer": answer, "meta": meta, "question": question, "ts": time.time()})

        def _write():
            pipe = self._client.pipeline()
            pipe.set(_ANSWER_KEY.format(key), entry, ex=CACHE_TTL_SECONDS)
            if query_embedding is not None:
                pipe.set(_EMB_KEY.format(key), json.dumps(list(map(float, query_embedding))), ex=CACHE_TTL_SECONDS)
                pipe.lrem(_ORDER_KEY, 0, key)
                pipe.lpush(_ORDER_KEY, key)
                pipe.ltrim(_ORDER_KEY, 0, CACHE_MAX_ENTRIES - 1)
            pipe.execute()

        self._safe(_write)

    def stats(self) -> dict:
        if not self.enabled:
            return {"enabled": False}

        def _stats():
            return {"enabled": True, "cached_entries": self._client.llen(_ORDER_KEY)}

        return self._safe(_stats, {"enabled": False})
