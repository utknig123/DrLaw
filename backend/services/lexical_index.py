"""Real BM25 lexical retrieval (replaces the old ad-hoc keyword scorer).

Rebuilt in-memory from the chunk corpus at startup — for a few thousand
short legal chunks this takes milliseconds, so no persistence/sync
complexity is needed.
"""
import re

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


class BM25Index:
    def __init__(self):
        self._bm25 = None
        self._chunk_ids: list[str] = []

    def build(self, chunks: list[dict]):
        if not chunks:
            self._bm25 = None
            self._chunk_ids = []
            return
        corpus = [_tokenize(c.get("text", "")) for c in chunks]
        self._bm25 = BM25Okapi(corpus)
        self._chunk_ids = [c["chunk_id"] for c in chunks]

    @property
    def ready(self) -> bool:
        return self._bm25 is not None

    def search(self, query: str, top_k: int = 10) -> list[str]:
        """Return chunk_ids ranked by BM25 score, best first."""
        if not self.ready:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self._chunk_ids[i] for i in ranked[:top_k] if scores[i] > 0]
