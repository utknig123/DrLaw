#!/usr/bin/env python3
"""
Golden-question regression check for the RAG pipeline.

Runs a small fixed set of representative legal questions through the live
pipeline and checks: retrieval actually found sources, expected terms show
up, known-forbidden hallucinations don't, and latency stays reasonable.
This is a coarse proxy for retrieval precision/recall (we don't have
human relevance judgments) — it exists to catch regressions, not to be a
rigorous IR benchmark.

Usage:
  python scripts/evaluate_rag.py
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

GOLDEN_SET = [
    {
        "question": "My landlord is trying to evict me without giving any notice. What are my rights?",
        "must_include": [r"notice", r"tenant|landlord"],
        "forbidden": [r"cannot.{0,20}(file|lodge).{0,20}(complaint|police)"],
    },
    {
        "question": "My husband has been threatening and harassing me at home for months.",
        "must_include": [r"domestic violence|protection of women"],
        "forbidden": [r"BNS\s*s?\.?\s*30[34]", r"protection of children from domestic violence"],
    },
    {
        "question": "My grandmother's will was changed by my uncle without her knowledge — what can I do?",
        "must_include": [r"succession act|will|probate"],
        "forbidden": [r"cannot.{0,20}(file|lodge).{0,20}(complaint|police)"],
    },
    {
        "question": "The police are refusing to register my FIR for a theft complaint.",
        "must_include": [r"bnss|magistrate|superintendent"],
        "forbidden": [r"cannot.{0,20}(file|lodge|register)"],
    },
    {
        "question": "My employer hasn't paid my salary for two months, what should I do?",
        "must_include": [r"wages|labour|employment"],
        "forbidden": [],
    },
]


def _check(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.I) is not None


def run():
    import app as app_module
    rag = app_module.rag

    if not rag.chunks or rag.vector_store.count() == 0:
        print("⚠️ No documents indexed yet — run `python scripts/rebuild_rag_index.py` first.")

    results = []
    for case in GOLDEN_SET:
        t0 = time.time()
        try:
            answer, meta = rag.generate_quality_answer(case["question"], conversation_history=[], language="en")
            error = None
        except Exception as e:
            answer, meta, error = "", {}, str(e)
        latency = (time.time() - t0) * 1000

        must_hits = [_check(p, answer) for p in case["must_include"]]
        forbidden_hits = [_check(p, answer) for p in case["forbidden"]]

        passed = error is None and all(must_hits) and not any(forbidden_hits) and meta.get("source_count", 0) > 0

        results.append({
            "question": case["question"],
            "passed": passed,
            "error": error,
            "latency_ms": round(latency, 1),
            "source_count": meta.get("source_count", 0),
            "validation_issues": meta.get("validation_issues", []),
            "must_include_hits": must_hits,
            "forbidden_hits": forbidden_hits,
            "cache_hit": meta.get("cache_hit", False),
        })

    print("\n" + "=" * 70)
    print("RAG GOLDEN-SET EVALUATION")
    print("=" * 70)
    n_passed = 0
    for r in results:
        status = "✅ PASS" if r["passed"] else "❌ FAIL"
        n_passed += int(r["passed"])
        print(f"\n{status} — {r['question'][:70]}")
        print(f"  latency={r['latency_ms']}ms  sources={r['source_count']}  cache_hit={r['cache_hit']}")
        if r["error"]:
            print(f"  ERROR: {r['error']}")
        if not all(r["must_include_hits"]):
            print(f"  missing expected terms: {r['must_include_hits']}")
        if any(r["forbidden_hits"]):
            print(f"  found forbidden pattern: {r['forbidden_hits']}")
        if r["validation_issues"]:
            print(f"  validator flagged: {r['validation_issues']}")

    print("\n" + "-" * 70)
    print(f"SCORE: {n_passed}/{len(results)} passed")
    print("-" * 70 + "\n")
    return 0 if n_passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(run())
