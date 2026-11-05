"""Qdrant vector store wrapper — HNSW-indexed dense retrieval.

Two modes:
  - QDRANT_URL set: talks to a real Qdrant server (e.g. the `qdrant`
    container in docker-compose.yml) over HTTP/gRPC. REQUIRED whenever more
    than one process needs the store at once — e.g. gunicorn with
    `--workers > 1` — because...
  - QDRANT_URL unset: embedded/local mode (on-disk, in-process, no server to
    run). Only safe for a single process at a time — Qdrant's local storage
    takes an exclusive lock, so a second process pointed at the same path
    will fail to start. Fine for local dev (`python app.py`) or a
    single-worker deployment; NOT fine for multi-worker gunicorn without
    QDRANT_URL set.
"""
import os
import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

COLLECTION = "legal_chunks"
_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")  # fixed namespace for deterministic point IDs


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class VectorStore:
    def __init__(self, storage_dir: str, vector_size: int | None = None):
        self.vector_size = vector_size
        qdrant_url = os.environ.get("QDRANT_URL")
        if qdrant_url:
            self.client = QdrantClient(url=qdrant_url, api_key=os.environ.get("QDRANT_API_KEY"))
        else:
            path = os.path.join(storage_dir, "qdrant_local")
            os.makedirs(path, exist_ok=True)
            try:
                self.client = QdrantClient(path=path)
            except RuntimeError as e:
                if "already accessed" in str(e).lower() or "lock" in str(e).lower():
                    raise RuntimeError(
                        "Qdrant local storage is already locked by another process. "
                        "If you're running more than one worker/process (e.g. gunicorn "
                        "--workers > 1), set QDRANT_URL to point at a real Qdrant server "
                        "instead of using embedded/local mode."
                    ) from e
                raise
        self._ensured = False

    def ensure_collection(self, vector_size: int):
        self.vector_size = vector_size
        if self._ensured:
            return
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                collection_name=COLLECTION,
                vectors_config=qm.VectorParams(
                    size=vector_size,
                    distance=qm.Distance.COSINE,
                    hnsw_config=qm.HnswConfigDiff(m=16, ef_construct=128, full_scan_threshold=1000),
                ),
            )
        self._ensured = True

    def count(self) -> int:
        try:
            return self.client.count(COLLECTION, exact=True).count
        except Exception:
            return 0

    def clear(self):
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self._ensured = False

    def upsert(self, chunks: list[dict], vectors) -> int:
        """chunks: list of dicts with at least chunk_id/text/source/parent_id/parent_text.
        vectors: array-like, one row per chunk, same order."""
        if not chunks:
            return 0
        self.ensure_collection(len(vectors[0]))
        points = [
            qm.PointStruct(
                id=_point_id(c["chunk_id"]),
                vector=[float(x) for x in vec],
                payload={
                    "chunk_id": c["chunk_id"],
                    "parent_id": c.get("parent_id", c["chunk_id"]),
                    "text": c["text"],
                    "parent_text": c.get("parent_text", c["text"]),
                    "source": c.get("source", "unknown"),
                    "page": c.get("page", "N/A"),
                },
            )
            for c, vec in zip(chunks, vectors)
        ]
        # Batch to keep memory bounded on a small instance.
        batch_size = 128
        for i in range(0, len(points), batch_size):
            self.client.upsert(collection_name=COLLECTION, points=points[i:i + batch_size])
        return len(points)

    def search(self, query_vector, top_k: int = 20, score_threshold: float | None = None) -> list[dict]:
        if not self.client.collection_exists(COLLECTION):
            return []
        try:
            hits = self.client.query_points(
                collection_name=COLLECTION,
                query=[float(x) for x in query_vector],
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True,
            ).points
        except Exception as e:
            print(f"⚠️ Qdrant search error: {e}")
            return []
        return [{**h.payload, "score": h.score} for h in hits]
