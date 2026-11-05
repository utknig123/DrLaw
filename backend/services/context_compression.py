"""Extractive context compression.

Instead of hard-truncating a chunk mid-sentence at a fixed char limit (the
old behavior, and a real source of citation hallucination — the model would
see a clause cut off half-way through), this scores each *sentence* in the
selected (parent) passages against the query and keeps only the most
relevant ones, in original order, up to a character budget. No extra LLM
call — a batched embedding similarity pass (falls back to lexical overlap
if embeddings aren't available), so it adds negligible latency.
"""
import re

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    parts = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    return parts or [text]


def _lexical_scores(query: str, sentences: list[str]) -> list[float]:
    q_terms = {t.lower() for t in re.findall(r"[a-zA-Z0-9]+", query) if len(t) > 2}
    scores = []
    for sent in sentences:
        s_terms = {t.lower() for t in re.findall(r"[a-zA-Z0-9]+", sent)}
        overlap = len(q_terms & s_terms)
        scores.append(float(overlap))
    return scores


def _cosine_sim_matrix(query_vec, sent_vecs):
    import numpy as np
    q = np.asarray(query_vec, dtype=float).reshape(-1)
    q = q / (np.linalg.norm(q) + 1e-9)
    m = np.asarray(sent_vecs, dtype=float)
    norms = np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
    m = m / norms
    return m @ q


def compress_context(
    query: str,
    selected: list[dict],
    max_chars: int,
    embed_fn=None,
    sentences_per_chunk: int = 5,
    text_key: str = "parent_text",
) -> tuple[str, list[dict]]:
    """selected: ranked list of chunk dicts (source/page/text_key).
    embed_fn: optional callable(list[str]) -> 2D array of embeddings, used for
        both the query and candidate sentences (batched together for speed).
    Returns (context_string, citations)."""
    if not selected:
        return "No matching documents.", []

    per_chunk_sentences = []
    for chunk in selected:
        text = chunk.get(text_key) or chunk.get("text", "")
        sentences = _split_sentences(text)
        per_chunk_sentences.append(sentences)

    all_sentences = [s for group in per_chunk_sentences for s in group]
    scores_flat = None
    if embed_fn is not None and all_sentences:
        try:
            batch = [query] + all_sentences
            vecs = embed_fn(batch)
            query_vec, sent_vecs = vecs[0], vecs[1:]
            scores_flat = list(_cosine_sim_matrix(query_vec, sent_vecs))
        except Exception as e:
            print(f"⚠️ Embedding-based compression failed, using lexical fallback: {e}")

    context_parts, citations = [], []
    total_chars = 0
    cursor = 0
    for chunk, sentences in zip(selected, per_chunk_sentences):
        n = len(sentences)
        if scores_flat is not None:
            chunk_scores = scores_flat[cursor:cursor + n]
        else:
            chunk_scores = _lexical_scores(query, sentences)
        cursor += n

        if n <= sentences_per_chunk:
            keep_idx = set(range(n))
        else:
            ranked = sorted(range(n), key=lambda i: -chunk_scores[i])[:sentences_per_chunk]
            keep_idx = set(ranked) | {0}  # always keep the opening sentence for definitional context

        kept = [sentences[i] for i in sorted(keep_idx)]
        text = " ".join(kept)

        source = chunk.get("source", "Legal Document")
        page = chunk.get("page", "N/A")
        part = f"[Source: {source}, Page: {page}]\n{text}"
        if total_chars + len(part) > max_chars and context_parts:
            break
        total_chars += len(part)
        context_parts.append(part)
        citations.append({
            "source": source, "page": page,
            "chunk_id": chunk.get("chunk_id"), "score": chunk.get("rerank_score", chunk.get("score")),
        })

    return ("\n\n---\n\n".join(context_parts) if context_parts else "No matching documents."), citations
