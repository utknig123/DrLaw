"""Aggregate real metrics from llm_metrics.jsonl for the admin dashboard —
retrieval latency breakdown, hallucination rate, token usage, cache hit
rate. Replaces the old hand-typed/static scoreboard with numbers computed
from what the app actually logged.
"""
import json
import os
import statistics

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
METRICS_FILE = os.path.join(DATA_DIR, "llm_metrics.jsonl")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * pct
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def load_recent_entries(limit: int = 1000) -> list[dict]:
    if not os.path.exists(METRICS_FILE):
        return []
    entries = []
    try:
        with open(METRICS_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        print(f"⚠️ Could not read metrics file: {e}")
        return []
    return entries[-limit:]


def compute_metrics_summary(limit: int = 1000) -> dict:
    entries = load_recent_entries(limit)
    if not entries:
        return {"count": 0}

    ok = [e for e in entries if not e.get("error")]
    latencies = [e["latency_ms"] for e in ok if e.get("latency_ms") is not None]
    cache_hits = [e for e in ok if e.get("cache_hit")]
    non_cache = [e for e in ok if not e.get("cache_hit")]
    hallucinated = [e for e in ok if e.get("hallucination_flags", 0) > 0]
    source_counts = [e.get("source_count", 0) for e in ok]
    prompt_tokens = [e["prompt_tokens"] for e in ok if e.get("prompt_tokens")]
    completion_tokens = [e["completion_tokens"] for e in ok if e.get("completion_tokens")]

    retrieval_stage_totals: dict[str, list[float]] = {}
    for e in non_cache:
        timings = e.get("retrieval_timings") or {}
        for k, v in timings.items():
            retrieval_stage_totals.setdefault(k, []).append(v)
    retrieval_avg = {k: round(statistics.mean(v), 1) for k, v in retrieval_stage_totals.items()}

    topic_counts: dict[str, int] = {}
    for e in ok:
        for t in e.get("topics") or []:
            topic_counts[t] = topic_counts.get(t, 0) + 1

    zero_source = [e for e in ok if e.get("source_count", 0) == 0]

    return {
        "count": len(entries),
        "error_count": len(entries) - len(ok),
        "latency_ms": {
            "avg": round(statistics.mean(latencies), 1) if latencies else 0,
            "p50": round(_percentile(latencies, 0.5), 1),
            "p95": round(_percentile(latencies, 0.95), 1),
            "max": round(max(latencies), 1) if latencies else 0,
        },
        "cache_hit_rate": round(len(cache_hits) / len(ok), 3) if ok else 0,
        "hallucination_rate": round(len(hallucinated) / len(ok), 3) if ok else 0,
        "zero_retrieval_rate": round(len(zero_source) / len(ok), 3) if ok else 0,
        "avg_source_count": round(statistics.mean(source_counts), 2) if source_counts else 0,
        "avg_prompt_tokens": round(statistics.mean(prompt_tokens), 1) if prompt_tokens else None,
        "avg_completion_tokens": round(statistics.mean(completion_tokens), 1) if completion_tokens else None,
        "retrieval_stage_avg_ms": retrieval_avg,
        "topic_counts": dict(sorted(topic_counts.items(), key=lambda x: -x[1])),
        "refinement_used_rate": round(sum(1 for e in ok if e.get("refinement_used")) / len(ok), 3) if ok else 0,
        "model_b_used_rate": round(sum(1 for e in ok if e.get("model_b_used")) / len(ok), 3) if ok else 0,
    }
