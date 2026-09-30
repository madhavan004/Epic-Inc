"""
Eval Runner — Automated Test Suite & Benchmark Scorecard Generator.

Assignment 2 Deliverable: Runs all 45 questions from data/questions.json,
evaluates retrieval hit rate across categories, difficulty levels, and priority questions,
generates LLM answers (if OpenAI key is configured), and saves a comprehensive scorecard
to data/eval_results.json.

Usage:
    python scripts/eval_runner.py
    python scripts/eval_runner.py --top-k 5 --mode bm25
    python scripts/eval_runner.py --generate --max-questions 10
"""
import argparse
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    QUESTIONS_PATH,
    DATA_DIR,
    DEFAULT_TOP_K,
    get_openai_api_key,
)
from app.rag_engine import RAGEngine


def run_benchmark_suite(
    top_k: int = DEFAULT_TOP_K,
    mode: str = "hybrid",
    run_generation: bool = False,
    max_questions: Optional[int] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if not QUESTIONS_PATH.exists():
        raise FileNotFoundError(f"Questions file not found at: {QUESTIONS_PATH}")

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions: List[Dict[str, Any]] = json.load(f)

    if max_questions:
        questions = questions[:max_questions]

    engine = RAGEngine()
    total_questions = len(questions)
    out_file = output_path or (DATA_DIR / "eval_results.json")

    print("\n" + "=" * 80)
    print(f"🚀 EPIC-INC EVALUATION RUNNER — BENCHMARK SCORECARD")
    print(f"   Evaluated: {total_questions} Questions | Mode: {mode.upper()} | Top-K: {top_k} | Generation: {run_generation}")
    print("=" * 80 + "\n")

    eval_records = []
    category_stats = {}
    difficulty_stats = {"easy": {"total": 0, "hits": 0}, "medium": {"total": 0, "hits": 0}, "hard": {"total": 0, "hits": 0}}
    priority_stats = {"total": 0, "hits": 0}
    failed_questions = []

    retrieval_hits_count = 0
    total_cost_usd = 0.0
    start_time = time.time()

    for idx, q in enumerate(questions, start=1):
        q_id = q.get("id", idx)
        q_text = q["question"]
        category = q.get("category", "unknown")
        sub_type = q.get("sub_type", "N/A")
        difficulty = q.get("difficulty", "medium").lower()
        is_priority = q.get("priority", False)

        expected_chunks = q.get("expected_chunks")
        expected_pages = set()
        if expected_chunks:
            for chk in expected_chunks:
                p = chk.get("page")
                if isinstance(p, list):
                    expected_pages.update(p)
                elif p is not None:
                    expected_pages.add(p)
        elif q.get("page"):
            p = q["page"]
            if isinstance(p, list):
                expected_pages.update(p)
            else:
                expected_pages.add(p)

        # Execute retrieval based on selected mode
        t0 = time.time()
        retrieved_chunks = []
        if mode == "bm25":
            retrieved_chunks = engine.retriever.bm25_search(q_text, top_k=top_k)
        elif mode == "dense":
            if engine.vector_store.is_indexed():
                retrieved_chunks = engine.vector_store.search(q_text, top_k=top_k)
            else:
                retrieved_chunks = engine.retriever.bm25_search(q_text, top_k=top_k)
        else:  # hybrid
            if engine.vector_store.is_indexed():
                retrieved_chunks = engine.retriever.retrieve(q_text, top_k=top_k, use_hybrid=True)
            else:
                retrieved_chunks = engine.retriever.bm25_search(q_text, top_k=top_k)

        latency = time.time() - t0
        retrieved_pages = [c.get("page") for c in retrieved_chunks]
        retrieved_pages_set = set(retrieved_pages)

        # Check retrieval hit
        is_hit = False
        if not expected_pages:
            # Out-of-scope or Ambiguous questions have no expected passage
            is_hit = True
        else:
            overlap = expected_pages.intersection(retrieved_pages_set)
            is_hit = len(overlap) > 0

        if is_hit:
            retrieval_hits_count += 1

        # Track Category Stats
        if category not in category_stats:
            category_stats[category] = {"total": 0, "hits": 0, "refusal_correct": 0}
        category_stats[category]["total"] += 1
        if is_hit:
            category_stats[category]["hits"] += 1

        # Track Difficulty Stats
        if difficulty in difficulty_stats:
            difficulty_stats[difficulty]["total"] += 1
            if is_hit:
                difficulty_stats[difficulty]["hits"] += 1

        # Track Priority Stats
        if is_priority:
            priority_stats["total"] += 1
            if is_hit:
                priority_stats["hits"] += 1

        # Answer generation (optional)
        answer = ""
        cost = 0.0
        refusal_correct = None
        failure_reason = None

        if not is_hit:
            failure_reason = f"Retrieval Miss: Expected page(s) {sorted(list(expected_pages))} not in top-{top_k} ({retrieved_pages})"
            failed_questions.append({
                "id": q_id,
                "question": q_text,
                "category": category,
                "sub_type": sub_type,
                "reason": failure_reason,
            })

        if run_generation and engine.api_key:
            try:
                res = engine.query(q_text, top_k=top_k, use_hybrid=(mode != "bm25"))
                answer = res["answer"]
                cost = res["cost_usd"]
                total_cost_usd += cost

                if category == "out-of-scope":
                    refusal_keywords = ["don't have information", "not found", "outside", "out of scope", "cannot answer"]
                    refusal_correct = any(rk in answer.lower() for rk in refusal_keywords)
                    if refusal_correct:
                        category_stats[category]["refusal_correct"] += 1
                    else:
                        failed_questions.append({
                            "id": q_id,
                            "question": q_text,
                            "category": category,
                            "sub_type": sub_type,
                            "reason": "Generation Failure: Model failed to refuse out-of-scope question",
                        })
            except Exception as e:
                answer = f"Error: {e}"

        record = {
            "id": q_id,
            "question": q_text,
            "category": category,
            "sub_type": sub_type,
            "difficulty": difficulty,
            "priority": is_priority,
            "expected_pages": sorted(list(expected_pages)),
            "retrieved_pages": retrieved_pages,
            "retrieval_hit": is_hit,
            "latency_sec": round(latency, 4),
            "answer": answer,
            "refusal_correct": refusal_correct,
            "cost_usd": cost,
        }
        eval_records.append(record)

        # Print progress line
        sym = "✅ HIT " if is_hit else "❌ MISS"
        pri_str = "⭐" if is_priority else "  "
        print(f"[{idx:02d}/{total_questions:02d}] {sym} {pri_str} [{category.upper():15s}] Q: {q_text[:50]}...")

    elapsed_time = time.time() - start_time
    overall_hit_rate = (retrieval_hits_count / max(total_questions, 1)) * 100

    # Build final scorecard summary
    scorecard = {
        "timestamp": datetime.now().isoformat(),
        "total_questions": total_questions,
        "mode": mode,
        "top_k": top_k,
        "elapsed_seconds": round(elapsed_time, 2),
        "overall_retrieval_hit_rate_pct": round(overall_hit_rate, 2),
        "total_cost_usd": round(total_cost_usd, 6),
        "priority_questions_hit_rate_pct": round(
            (priority_stats["hits"] / max(priority_stats["total"], 1)) * 100, 2
        ),
        "category_breakdown": category_stats,
        "difficulty_breakdown": difficulty_stats,
        "priority_stats": priority_stats,
        "failed_questions_count": len(failed_questions),
        "failed_questions": failed_questions,
        "records": eval_records,
    }

    # Save to data/eval_results.json
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(scorecard, f, ensure_ascii=False, indent=2)

    # Print Summary Scorecard Table
    print("\n" + "=" * 80)
    print("📊 BENCHMARK SCORECARD SUMMARY")
    print("=" * 80)
    print(f"🎯 Total Questions Evaluated:    {total_questions}")
    print(f"📈 Overall Retrieval Hit Rate:  {overall_hit_rate:.1f}% ({retrieval_hits_count}/{total_questions})")
    print(f"⭐ Priority Questions Hit Rate: {(priority_stats['hits']/max(priority_stats['total'],1))*100:.1f}% ({priority_stats['hits']}/{priority_stats['total']})")
    print(f"⏱️ Total Execution Time:         {elapsed_time:.2f}s (avg {elapsed_time/total_questions*1000:.1f}ms/query)")
    if run_generation:
        print(f"💰 Total Generation Cost:       ${total_cost_usd:.5f}")

    print("\n📁 Category Breakdown:")
    print(f"  {'Category':20s} | {'Hits / Total':14s} | {'Hit Rate':10s} | {'Refusal Status':15s}")
    print("  " + "-" * 66)
    for cat, s in category_stats.items():
        rate = (s["hits"] / max(s["total"], 1)) * 100
        ref_status = f"{s['refusal_correct']}/{s['total']} correct" if "out-of-scope" in cat and run_generation else "N/A"
        print(f"  {cat:20s} | {s['hits']:2d} / {s['total']:2d}       | {rate:5.1f}%    | {ref_status:15s}")

    print("\n⚡ Difficulty Breakdown:")
    for diff, s in difficulty_stats.items():
        rate = (s["hits"] / max(s["total"], 1)) * 100
        print(f"  - {diff.capitalize():8s}: {s['hits']:2d}/{s['total']:2d} ({rate:.1f}%)")

    if failed_questions:
        print(f"\n⚠️ Failed Questions ({len(failed_questions)}):")
        for fq in failed_questions:
            print(f"  • [#{fq['id']:02d}] {fq['question'][:65]}...")
            print(f"    Reason: {fq['reason']}")
    else:
        print("\n🎉 ALL QUESTIONS PASSED RETRIEVAL CHECKS!")

    print(f"\n💾 Complete JSON scorecard saved to: {out_file}")
    print("=" * 80 + "\n")

    return scorecard


def main():
    parser = argparse.ArgumentParser(description="Epic-Inc Automated Benchmark Evaluation Runner")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of retrieved chunks")
    parser.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid", help="Retrieval strategy")
    parser.add_argument("--generate", action="store_true", help="Generate full LLM responses (requires OPENAI_API_KEY)")
    parser.add_argument("--max-questions", type=int, default=None, help="Limit number of questions to evaluate")
    parser.add_argument("--output", type=Path, default=None, help="Path to save output JSON scorecard")

    args = parser.parse_args()
    run_benchmark_suite(
        top_k=args.top_k,
        mode=args.mode,
        run_generation=args.generate,
        max_questions=args.max_questions,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
