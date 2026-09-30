"""
Epic Inc — Evaluation Runner (Assignment 2 Benchmark Toolkit)
Executes full benchmark evaluation against data/questions.json across all 5 categories.
Produces a scorecard with retrieval hit rates, category/difficulty breakdown, and saves to data/eval_results.json.

Usage:
    .venv/bin/python scripts/eval_runner.py
    .venv/bin/python scripts/eval_runner.py --top-k 4 --no-generation
    .venv/bin/python scripts/eval_runner.py --dense-only
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    QUESTIONS_PATH,
    CHUNKS_PATH,
    INDEX_PATH,
    EVAL_RESULTS_PATH,
    DEFAULT_TOP_K,
    get_openai_api_key,
)
from app.rag_engine import RAGEngine


def run_evaluation(
    top_k: int = DEFAULT_TOP_K,
    use_hybrid: bool = True,
    dense_only: bool = False,
    bm25_only: bool = False,
    run_generation: bool = False,
    max_questions: Optional[int] = None,
    output_path: Path = EVAL_RESULTS_PATH,
) -> Dict[str, Any]:
    if not QUESTIONS_PATH.exists():
        raise FileNotFoundError(f"Questions file not found at: {QUESTIONS_PATH}")

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    if max_questions and max_questions > 0:
        questions = questions[:max_questions]

    engine = RAGEngine()
    if not engine.vector_store.is_indexed():
        print("⚠️ Warning: FAISS index not found. Loading chunks for keyword/BM25 fallback.")

    total_questions = len(questions)
    retrieval_hits = 0
    records = []
    category_stats = {}
    difficulty_stats = {}
    failed_questions = []

    mode_name = "Dense Only" if dense_only else ("BM25 Only" if bm25_only else "Hybrid RRF (Dense + BM25)")

    print("\n" + "=" * 78)
    print(f"🚀 EPIC INC — RAG BENCHMARK EVALUATION RUNNER")
    print(f"Total Questions: {total_questions} | Mode: {mode_name} | Top-K: {top_k}")
    print(f"Generation Enabled: {run_generation}")
    print("=" * 78 + "\n")

    t_start = time.time()

    for idx, q_data in enumerate(questions, start=1):
        q_id = q_data.get("id", f"q_{idx}")
        q_text = q_data["question"]
        cat = q_data.get("category", "unknown")
        sub_type = q_data.get("sub_type", "none")
        difficulty = q_data.get("difficulty", "medium")
        is_priority = q_data.get("priority", False)

        # Expected pages
        expected_chunks = q_data.get("expected_chunks")
        expected_pages = set()
        if expected_chunks:
            for chk in expected_chunks:
                p = chk.get("page")
                if isinstance(p, list):
                    expected_pages.update(p)
                elif p is not None:
                    expected_pages.add(p)

        # Execute Retrieval
        t0 = time.time()
        if bm25_only:
            retrieved = engine.retriever.bm25_search(q_text, top_k=top_k)
        elif dense_only:
            retrieved = engine.retriever.retrieve(q_text, top_k=top_k, use_hybrid=False)
        else:
            retrieved = engine.retriever.retrieve(q_text, top_k=top_k, use_hybrid=True)
        retrieval_time = time.time() - t0

        retrieved_pages = [c.get("page") for c in retrieved if c.get("page") is not None]
        retrieved_pages_set = set(retrieved_pages)

        # Evaluate Hit Rate
        is_hit = False
        if not expected_pages:
            # Out of scope / ambiguous questions have no expected corpus chunks
            is_hit = True
        else:
            overlap = expected_pages.intersection(retrieved_pages_set)
            is_hit = len(overlap) > 0

        if is_hit:
            retrieval_hits += 1
        else:
            failed_questions.append({
                "id": q_id,
                "question": q_text,
                "category": cat,
                "difficulty": difficulty,
                "expected_pages": list(expected_pages),
                "retrieved_pages": list(retrieved_pages_set),
                "reason": "Expected page not in top-k retrieved passages",
            })

        # Category stats
        if cat not in category_stats:
            category_stats[cat] = {"total": 0, "hits": 0, "refusal_correct": 0}
        category_stats[cat]["total"] += 1
        if is_hit:
            category_stats[cat]["hits"] += 1

        # Difficulty stats
        if difficulty not in difficulty_stats:
            difficulty_stats[difficulty] = {"total": 0, "hits": 0}
        difficulty_stats[difficulty]["total"] += 1
        if is_hit:
            difficulty_stats[difficulty]["hits"] += 1

        # Optional LLM generation
        answer = ""
        cost = 0.0
        refusal_ok = None
        if run_generation and engine.api_key:
            try:
                res = engine.query(q_text, top_k=top_k, use_hybrid=use_hybrid)
                answer = res["answer"]
                cost = res["cost_usd"]
                if cat == "out-of-scope":
                    refusal_ok = "don't have information" in answer.lower() or "not mentioned" in answer.lower()
                    if refusal_ok:
                        category_stats[cat]["refusal_correct"] += 1
            except Exception as e:
                answer = f"Error during generation: {e}"

        record = {
            "id": q_id,
            "category": cat,
            "sub_type": sub_type,
            "difficulty": difficulty,
            "priority": is_priority,
            "question": q_text,
            "retrieval_hit": is_hit,
            "expected_pages": list(expected_pages),
            "retrieved_pages": retrieved_pages,
            "retrieval_time_sec": round(retrieval_time, 4),
            "answer": answer,
            "refusal_correct": refusal_ok,
            "cost_usd": cost,
        }
        records.append(record)

        hit_symbol = "✅" if is_hit else "❌"
        priority_flag = "⭐" if is_priority else "  "
        print(f"[{idx:02d}/{total_questions:02d}] {hit_symbol} {priority_flag} [{cat:<15}] {q_text[:50]}... ({retrieval_time*1000:.1f}ms)")

    total_duration = time.time() - t_start
    hit_rate = (retrieval_hits / total_questions) * 100

    # Build Summary Scorecard
    scorecard = {
        "evaluation_timestamp": datetime.now().isoformat(),
        "mode": mode_name,
        "top_k": top_k,
        "total_questions": total_questions,
        "total_retrieval_hits": retrieval_hits,
        "overall_retrieval_hit_rate_pct": round(hit_rate, 2),
        "total_duration_sec": round(total_duration, 2),
        "category_breakdown": {},
        "difficulty_breakdown": {},
        "failed_questions": failed_questions,
        "records": records,
    }

    print("\n" + "=" * 78)
    print("📊 EVALUATION SCORECARD SUMMARY")
    print("=" * 78)
    print(f"Overall Retrieval Hit Rate: {hit_rate:.1f}% ({retrieval_hits}/{total_questions})")
    print(f"Total Benchmark Duration:   {total_duration:.2f}s")

    print("\n📂 Category Breakdown:")
    print(f"{'Category':<20} | {'Hits / Total':<15} | {'Hit Rate (%)':<12}")
    print("-" * 55)
    for c, s in category_stats.items():
        c_pct = (s["hits"] / max(s["total"], 1)) * 100
        scorecard["category_breakdown"][c] = {
            "total": s["total"],
            "hits": s["hits"],
            "hit_rate_pct": round(c_pct, 1),
        }
        print(f"{c:<20} | {s['hits']:>2}/{s['total']:<12} | {c_pct:>6.1f}%")

    print("\n⚡ Difficulty Breakdown:")
    print(f"{'Difficulty':<20} | {'Hits / Total':<15} | {'Hit Rate (%)':<12}")
    print("-" * 55)
    for d, s in difficulty_stats.items():
        d_pct = (s["hits"] / max(s["total"], 1)) * 100
        scorecard["difficulty_breakdown"][d] = {
            "total": s["total"],
            "hits": s["hits"],
            "hit_rate_pct": round(d_pct, 1),
        }
        print(f"{d:<20} | {s['hits']:>2}/{s['total']:<12} | {d_pct:>6.1f}%")

    if failed_questions:
        print(f"\n⚠️ Missed Questions ({len(failed_questions)}):")
        for fq in failed_questions:
            print(f"  - [{fq['id']}] Expected p.{fq['expected_pages']} -> Retrieved p.{fq['retrieved_pages']} | {fq['question'][:60]}...")

    # Save to JSON
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(scorecard, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Full benchmark scorecard saved to: {output_path}\n")

    return scorecard


def main():
    parser = argparse.ArgumentParser(description="Epic Inc Full RAG Evaluation Runner")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-K passages to retrieve")
    parser.add_argument("--dense-only", action="store_true", help="Evaluate dense FAISS retrieval only")
    parser.add_argument("--bm25-only", action="store_true", help="Evaluate sparse BM25 retrieval only")
    parser.add_argument("--run-generation", action="store_true", help="Enable LLM answer generation and refusal checks")
    parser.add_argument("--max-questions", type=int, default=0, help="Max questions to evaluate (0 = all)")
    parser.add_argument("--output", type=str, default=str(EVAL_RESULTS_PATH), help="Output path for eval results JSON")

    args = parser.parse_args()

    run_evaluation(
        top_k=args.top_k,
        use_hybrid=not (args.dense_only or args.bm25_only),
        dense_only=args.dense_only,
        bm25_only=args.bm25_only,
        run_generation=args.run_generation,
        max_questions=args.max_questions if args.max_questions > 0 else None,
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    main()
