"""Regex-based legal knowledge graph: entities (Acts/Sections/Cases/Articles),
co-occurrence edges, and query-time graph expansion. Keyed by string chunk_id
so it stays stable across storage backends (Qdrant point order is not
guaranteed, unlike the old integer-index-into-a-Python-list scheme).
"""
import json
import os
import re
from collections import defaultdict

ACT_PATTERN = re.compile(
    r'\b(BNS|BNSS|BSA|IPC|CrPC|Evidence Act|Constitution|IT Act|'
    r'Payment of Wages Act|Industrial Disputes Act|RERA|GST Act|'
    r'Companies Act|Labour Code|SEBI Act|RBI Act)\b',
    re.I,
)
SECTION_PATTERN = re.compile(r'\b[Ss]ection\s+(\d+[A-Za-z]?)\b')
CASE_PATTERN = re.compile(
    r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+v\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b'
)
ARTICLE_PATTERN = re.compile(r'\b[Aa]rticle\s+(\d+[(\d)]*[(\d)]*)\b')


class KnowledgeGraph:
    def __init__(self, storage_dir: str):
        self.storage_dir = storage_dir
        self.graph_path = os.path.join(storage_dir, "knowledge_graph.json")
        self.nodes: dict = {}       # entity_id -> {type, label, chunk_ids: [str], source}
        self.edges: list = []       # {source, target, relation, chunk_id: str}
        self.chunk_entities: dict = {}  # chunk_id (str) -> [entity_ids]
        self._load()

    def _load(self):
        if os.path.exists(self.graph_path):
            try:
                with open(self.graph_path) as f:
                    data = json.load(f)
                self.nodes = data.get("nodes", {})
                self.edges = data.get("edges", [])
                self.chunk_entities = data.get("chunk_entities", {})
            except Exception as e:
                print(f"⚠️ Knowledge graph load error: {e}")

    def save(self):
        os.makedirs(self.storage_dir, exist_ok=True)
        with open(self.graph_path, "w") as f:
            json.dump({
                "nodes": self.nodes,
                "edges": self.edges,
                "chunk_entities": self.chunk_entities,
            }, f)

    def _entity_id(self, etype: str, label: str) -> str:
        return f"{etype}:{label.lower().strip()}"

    def extract_entities(self, text: str) -> list[dict]:
        entities = []
        for m in ACT_PATTERN.finditer(text):
            entities.append({"type": "act", "label": m.group(0)})
        for m in SECTION_PATTERN.finditer(text):
            entities.append({"type": "section", "label": f"Section {m.group(1)}"})
        for m in CASE_PATTERN.finditer(text):
            entities.append({"type": "case", "label": f"{m.group(1)} v. {m.group(2)}"})
        for m in ARTICLE_PATTERN.finditer(text):
            entities.append({"type": "article", "label": f"Article {m.group(1)}"})
        return entities

    def index_chunk(self, chunk_id: str, text: str, source: str = ""):
        entities = self.extract_entities(text)
        entity_ids = []
        for ent in entities:
            eid = self._entity_id(ent["type"], ent["label"])
            entity_ids.append(eid)
            if eid not in self.nodes:
                self.nodes[eid] = {
                    "type": ent["type"],
                    "label": ent["label"],
                    "chunk_ids": [],
                    "source": source,
                }
            if chunk_id not in self.nodes[eid]["chunk_ids"]:
                self.nodes[eid]["chunk_ids"].append(chunk_id)

        for i, e1 in enumerate(entity_ids):
            for e2 in entity_ids[i + 1:]:
                self.edges.append({
                    "source": e1, "target": e2,
                    "relation": "co_occurs", "chunk_id": chunk_id,
                })

        self.chunk_entities[chunk_id] = entity_ids

    def build_from_chunks(self, chunks: list[dict]):
        """Rebuild graph from all RAG chunks. Each chunk must have chunk_id/text/source."""
        self.nodes = {}
        self.edges = []
        self.chunk_entities = {}
        for chunk in chunks:
            self.index_chunk(chunk["chunk_id"], chunk.get("text", ""), chunk.get("source", ""))
        self.save()
        print(f"✅ Knowledge graph built: {len(self.nodes)} entities, {len(self.edges)} edges")

    def expand_query(self, query: str, max_chunks: int = 10) -> list[str]:
        """Return chunk_ids related to query entities via graph traversal, best first."""
        query_entities = self.extract_entities(query)
        query_lower = query.lower()
        related_chunks: dict[str, float] = defaultdict(float)

        for ent in query_entities:
            eid = self._entity_id(ent["type"], ent["label"])
            if eid in self.nodes:
                for cid in self.nodes[eid]["chunk_ids"]:
                    related_chunks[cid] += 2.0

        for eid, node in self.nodes.items():
            if node["label"].lower() in query_lower or any(
                w in node["label"].lower() for w in query_lower.split() if len(w) > 3
            ):
                for cid in node["chunk_ids"]:
                    related_chunks[cid] += 1.0

        seed_eids = {self._entity_id(ent["type"], ent["label"]) for ent in query_entities}
        for edge in self.edges:
            if edge["source"] in seed_eids and edge["target"] in self.nodes:
                for cid in self.nodes[edge["target"]]["chunk_ids"]:
                    related_chunks[cid] += 0.5
            if edge["target"] in seed_eids and edge["source"] in self.nodes:
                for cid in self.nodes[edge["source"]]["chunk_ids"]:
                    related_chunks[cid] += 0.5

        ranked = sorted(related_chunks.items(), key=lambda x: -x[1])
        return [cid for cid, _ in ranked[:max_chunks]]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60, weights: list[float] | None = None) -> list[tuple[str, float]]:
    """Merge multiple ranked chunk_id lists using weighted RRF. Returns (chunk_id, score) best first."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        for rank, cid in enumerate(ranking):
            scores[cid] += weight / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])
