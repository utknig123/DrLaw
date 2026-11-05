"""Log LLM query metrics for quality tracking."""
import json
import os
from datetime import datetime, timezone

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
METRICS_FILE = os.path.join(DATA_DIR, "llm_metrics.jsonl")


def log_query_metrics(
    question: str,
    *,
    model: str,
    latency_ms: float,
    refinement_used: bool,
    validation_issues: list[str],
    source_count: int,
    answer_chars: int,
    topics: list[str] | None = None,
    error: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    retrieval_timings: dict | None = None,
    cache_hit: bool = False,
    model_b_used: bool = False,
):
    os.makedirs(DATA_DIR, exist_ok=True)
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "question_preview": (question or "")[:120],
        "model": model,
        "latency_ms": round(latency_ms, 1),
        "refinement_used": refinement_used,
        "validation_issues": validation_issues or [],
        "hallucination_flags": len(validation_issues or []),
        "source_count": source_count,
        "answer_chars": answer_chars,
        "topics": topics or [],
        "error": error,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": (prompt_tokens or 0) + (completion_tokens or 0) if (prompt_tokens or completion_tokens) else None,
        "retrieval_timings": retrieval_timings or {},
        "cache_hit": cache_hit,
        "model_b_used": model_b_used,
    }
    try:
        with open(METRICS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"⚠️ Metrics log failed: {e}")
