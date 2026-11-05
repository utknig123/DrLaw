"""Hierarchical (parent/child) chunking with overlap.

Legal text loses meaning when cut mid-clause. This chunker builds large
"parent" sections first, then splits each parent into smaller overlapping
"child" chunks. Retrieval embeds and searches the children (precise
matching), but the LLM prompt is given each hit's *parent* text (small-to-big
retrieval) so the model sees the full clause/paragraph instead of a
truncated fragment — this is a major, cheap lever against citation
hallucination, and costs nothing extra at query time.
"""
import re

import nltk


def _ensure_punkt():
    for res in ("tokenizers/punkt", "tokenizers/punkt_tab"):
        try:
            nltk.data.find(res)
        except LookupError:
            try:
                nltk.download(res.split("/")[-1], quiet=True)
            except Exception:
                pass


class HierarchicalChunker:
    def __init__(self, parent_size: int = 2000, child_size: int = 450, overlap: int = 80):
        self.parent_size = parent_size
        self.child_size = child_size
        self.overlap = overlap
        _ensure_punkt()

    def _sentences(self, text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text or "").strip()
        if not text:
            return []
        try:
            return nltk.sent_tokenize(text)
        except Exception:
            return [text]

    def _aggregate(self, sentences: list[str], size: int) -> list[str]:
        chunks, current = [], ""
        for sent in sentences:
            if current and len(current) + len(sent) + 1 > size:
                chunks.append(current)
                current = sent
            else:
                current = f"{current} {sent}".strip() if current else sent
        if current:
            chunks.append(current)
        return chunks

    def _with_overlap(self, chunks: list[str]) -> list[str]:
        """Prefix each chunk (after the first) with the tail of the previous one."""
        if self.overlap <= 0 or len(chunks) < 2:
            return chunks
        out = [chunks[0]]
        for prev, cur in zip(chunks, chunks[1:]):
            tail = prev[-self.overlap:]
            out.append(f"{tail} {cur}".strip())
        return out

    def chunk_document(self, text: str, source: str) -> list[dict]:
        """Return child chunk dicts, each carrying its parent's full text for context."""
        sentences = self._sentences(text)
        if not sentences:
            return []
        parents = self._aggregate(sentences, self.parent_size)
        result = []
        for p_idx, parent_text in enumerate(parents):
            parent_id = f"{source}::p{p_idx}"
            children = self._with_overlap(self._aggregate(self._sentences(parent_text), self.child_size))
            for c_idx, child_text in enumerate(children):
                result.append({
                    "chunk_id": f"{parent_id}::c{c_idx}",
                    "parent_id": parent_id,
                    "text": child_text,
                    "parent_text": parent_text,
                    "source": source,
                })
        return result

    def chunk_text(self, text: str) -> list[str]:
        """Backward-compatible flat API — returns child chunk strings only."""
        return [c["text"] for c in self.chunk_document(text, source="unknown")]
