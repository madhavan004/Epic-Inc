"""
Epic Inc — Retrieval Checker (Assignment 2 Required Deliverable)
Inspects retrieval for a single question or question ID from data/questions.json.
Shows top-k retrieved passages, relevance scores, and compares with expected chunks.
Usage:
    .venv/bin/python scripts/retrieval_checker.py --id q_01
    .venv/bin/python scripts/retrieval_checker.py --question "What is a Control Acquisition Attack?"
    .venv/bin/python scripts/retrieval_checker.py --dense-only --id q_02
"""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    QUESTIONS_PATH,
    CHUNKS_PATH,
    INDEX_PATH,
    DEFAULT_TOP_K,
    get_openai_api_key,
)
from app.vector_store import VectorStore
from app.retriever import HybridRetriever


def inspect_retrieval(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    use_hybrid: bool = True,
    dense_only: bool = False,
    bm25_only: bool = False,
    expected_pages: Optional[List[int]] = None,
    category: Optional[str] = None,
    expected_answer: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs retrieval and checks against ground truth."""
    vs = VectorStore()
    retriever = HybridRetriever(vs)

    print("\n" + "=" * 75)
    print(f"🔍 RETRIEVAL CHECKER INSPECTION")
    print(f"Query: '{query}'")
    if category:
        print(f"Category: {category}")
    if expected_answer:
        print(f"Ground Truth Answer: {expected_answer}")
    if expected_pages:
        print(f"Expected Page(s): {expected_pages}")
    
    mode = "Dense Only" if dense_only else ("BM25 Only" if bm25_only else "Hybrid RRF (Dense + BM25)")
    print(f"Mode: {mode} | Top-K: {top_k}")
    print("=" * 75)

    if bm25_only:
        retrieved = retriever.bm25_search(query, top_k=top_k)
    elif dense_only:
        retrieved = retriever.retrieve(query, top_k=top_k, use_hybrid=False)
    else:
        retrieved = retriever.retrieve(query, top_k=top_k, use_hybrid=True)

    retrieved_pages = [c.get("page") for c in retrieved if c.get("page") is not None]
    
    print(f"\n📋 Retrieved {len(retrieved)} chunk(s):")
    for idx, c in enumerate(retrieved, start=1):
        src = c.get("source", "9781944548155.pdf")
        pg = c.get("page", "?")
        cid = c.get("chunk_id", f"c_{idx}")
        score = c.get("score")
        rrf = c.get("rrf_score")
        bm25 = c.get("bm25_score")

        scores_str = []
        if score is not None:
            scores_str.append(f"Vector Sim: {score:.3f}")
        if rrf is not None:
            scores_str.append(f"RRF: {rrf:.4f}")
        if bm25 is not None:
            scores_str.append(f"BM25: {bm25:.2f}")
        
        scores_line = " | ".join(scores_str)
        is_expected = expected_pages and pg in expected_pages
        mark = "🎯 [EXPECTED PAGE MATCH]" if is_expected else ""

        print(f"\n[{idx}] Page {pg} (Chunk: {cid}) {scores_line} {mark}")
        print(f"Source: {src}")
        txt = c.get("text", "").strip()
        preview = txt[:240] + "..." if len(txt) > 240 else txt
        print(f"Text Preview:\n  \"{preview}\"")

    # Evaluation Hit Check
    hit = False
    if expected_pages:
        overlap = set(expected_pages).intersection(set(retrieved_pages))
        hit = len(overlap) > 0
        print("\n" + "-" * 75)
        if hit:
            print(f"✅ RETRIEVAL RESULT: HIT (Found expected page(s) {list(overlap)} in top-{top_k})")
        else:
            print(f"❌ RETRIEVAL RESULT: MISS (Expected {expected_pages}, but retrieved {retrieved_pages})")
            print("💡 Debug Tip: Run with --bm25-only or check if query contains exact textbook keywords.")
        print("-" * 75 + "\n")
    else:
        print("\n" + "-" * 75)
        print("ℹ️ Note: No expected chunks defined for this query (e.g. out-of-scope or custom query).")
        print("-" * 75 + "\n")

    return {
        "query": query,
        "mode": mode,
        "top_k": top_k,
        "retrieved_pages": retrieved_pages,
        "expected_pages": expected_pages,
        "is_hit": hit,
        "chunks": retrieved,
    }


def main():
    parser = argparse.ArgumentParser(description="Epic Inc Retrieval Checker Tool")
    parser.add_argument("--id", type=str, help="Question ID from data/questions.json (e.g., q_01, q_02)")
    parser.add_argument("--question", type=str, help="Custom query string to test")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of chunks to retrieve")
    parser.add_argument("--dense-only", action="store_true", help="Use pure vector search without BM25")
    parser.add_argument("--bm25-only", action="store_true", help="Use pure BM25 search without vectors")

    args = parser.parse_args()

    # Load questions.json if available
    questions_map = {}
    if QUESTIONS_PATH.exists():
        with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
            for q in json.load(f):
                questions_map[q["id"]] = q

    query = args.question
    expected_pages = None
    category = None
    expected_ans = None

    if args.id:
        if args.id not in questions_map:
            print(f"❌ Error: Question ID '{args.id}' not found in {QUESTIONS_PATH}")
            print(f"Available IDs: {list(questions_map.keys())[:10]}...")
            sys.exit(1)
        q_data = questions_map[args.id]
        query = q_data["question"]
        category = q_data.get("category")
        expected_ans = q_data.get("expected_answer")
        exp_chunks = q_data.get("expected_chunks")
        if exp_chunks:
            expected_pages = [c["page"] for c in exp_chunks if "page" in c]

    if not query:
        # Default demo question if none provided
        print("No --question or --id provided. Running default diagnostic question:")
        query = "What is the primary objective of an attacker in a Control Acquisition Attack (CAA)?"
        expected_pages = [182]
        category = "factual"

    inspect_retrieval(
        query=query,
        top_k=args.top_k,
        use_hybrid=not (args.dense_only or args.bm25_only),
        dense_only=args.dense_only,
        bm25_only=args.bm25_only,
        expected_pages=expected_pages,
        category=category,
        expected_answer=expected_ans,
    )


if __name__ == "__main__":
    main()
