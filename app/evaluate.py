"""
Evaluation script to benchmark the RAG pipeline against data/questions.json.
Measures retrieval recall / hit-rate, response accuracy, refusal rate for out-of-scope, and token costs.
"""
import json
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import QUESTIONS_PATH, DATA_DIR, get_openai_api_key
from app.rag_engine import RAGEngine


def evaluate_retrieval_and_generation(
    top_k: int = 4,
    use_hybrid: bool = True,
    run_generation: bool = True,
    max_questions: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run evaluation across questions in data/questions.json.
    """
    if not QUESTIONS_PATH.exists():
        raise FileNotFoundError(f"Questions file not found at: {QUESTIONS_PATH}")

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    if max_questions:
        questions = questions[:max_questions]

    engine = RAGEngine()
    if not engine.vector_store.is_indexed():
        print("Vector index not found on disk. Please index the corpus first.")
        return {"error": "Index not found"}

    engine.vector_store.load()

    total_questions = len(questions)
    retrieval_hits = 0
    eval_records = []
    category_stats = {}
    total_cost = 0.0

    print(f"\n=======================================================")
    print(f"Starting Evaluation on {total_questions} Questions (Top-K={top_k}, Hybrid={use_hybrid})")
    print(f"=======================================================\n")

    for idx, q_data in enumerate(questions, start=1):
        q_text = q_data["question"]
        category = q_data.get("category", "unknown")
        sub_type = q_data.get("sub_type", "none")
        expected_chunks = q_data.get("expected_chunks")
        expected_pages = set()
        if expected_chunks:
            for chk in expected_chunks:
                p = chk.get("page")
                if isinstance(p, list):
                    expected_pages.update(p)
                elif p is not None:
                    expected_pages.add(p)

        # Retrieve
        t0 = time.time()
        retrieved = engine.retriever.retrieve(q_text, top_k=top_k, use_hybrid=use_hybrid)
        retrieval_time = time.time() - t0
        retrieved_pages = {c.get("page") for c in retrieved}

        # Check retrieval hit
        is_retrieval_hit = False
        if not expected_pages:
            # Out of scope / ambiguous have no expected chunks
            is_retrieval_hit = True
        else:
            # Check if at least one or all expected pages are retrieved
            overlap = expected_pages.intersection(retrieved_pages)
            is_retrieval_hit = len(overlap) > 0

        if is_retrieval_hit:
            retrieval_hits += 1

        # Track category stats
        if category not in category_stats:
            category_stats[category] = {"total": 0, "hits": 0, "refusal_correct": 0}
        category_stats[category]["total"] += 1
        if is_retrieval_hit:
            category_stats[category]["hits"] += 1

        answer = ""
        cost = 0.0
        refusal_correct = None

        if run_generation:
            try:
                res = engine.query(q_text, top_k=top_k, use_hybrid=use_hybrid)
                answer = res["answer"]
                cost = res["cost_usd"]
                total_cost += cost

                # Verify out-of-scope refusal
                if category == "out-of-scope":
                    refusal_keywords = ["don't have information", "not found", "outside", "out of scope", "cannot answer"]
                    if any(rk in answer.lower() for rk in refusal_keywords):
                        category_stats[category]["refusal_correct"] += 1
                        refusal_correct = True
                    else:
                        refusal_correct = False
            except Exception as e:
                answer = f"Error: {e}"

        record = {
            "id": idx,
            "question": q_text,
            "category": category,
            "sub_type": sub_type,
            "difficulty": q_data.get("difficulty"),
            "priority": q_data.get("priority", False),
            "expected_pages": list(expected_pages),
            "retrieved_pages": list(retrieved_pages),
            "retrieval_hit": is_retrieval_hit,
            "retrieval_time_sec": round(retrieval_time, 4),
            "answer": answer,
            "refusal_correct": refusal_correct,
            "cost_usd": cost,
        }
        eval_records.append(record)

        hit_sym = "[HIT]" if is_retrieval_hit else "[MISS]"
        print(f"[{idx:02d}/{total_questions:02d}] {hit_sym:6s} [{category.upper():15s}] {q_text[:50]}... (pages: {list(retrieved_pages)})")

    overall_hit_rate = (retrieval_hits / total_questions) * 100

    results_summary = {
        "total_questions": total_questions,
        "overall_retrieval_hit_rate_pct": round(overall_hit_rate, 2),
        "total_eval_cost_usd": round(total_cost, 6),
        "category_breakdown": category_stats,
        "records": eval_records,
    }

    # Save results to file
    out_path = DATA_DIR / "eval_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, ensure_ascii=False, indent=2)

    print(f"\n=======================================================")
    print(f"Evaluation Summary:")
    print(f"Total Questions: {total_questions}")
    print(f"Retrieval Recall / Hit Rate: {overall_hit_rate:.2f}%")
    print(f"Category Breakdown:")
    for cat, stats in category_stats.items():
        hit_pct = (stats["hits"] / max(stats["total"], 1)) * 100
        extra = f", Refusal Correct: {stats['refusal_correct']}/{stats['total']}" if "out-of-scope" in cat else ""
        print(f"  - {cat:16s}: {stats['hits']}/{stats['total']} ({hit_pct:.1f}%){extra}")
    print(f"Results saved to: {out_path}")
    print(f"=======================================================\n")

    return results_summary


if __name__ == "__main__":
    # Check if OpenAI API key is set before running full generation
    has_key = bool(get_openai_api_key())
    evaluate_retrieval_and_generation(run_generation=has_key)
