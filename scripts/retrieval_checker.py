"""
Retrieval Checker — Systematic Inspection Tool for Epic-Inc RAG Assistant.

Assignment 2 Deliverable: Inspects retrieval for a single question,
evaluating top-k retrieved chunks, scores (Dense FAISS, Sparse BM25, and Hybrid RRF),
and checks whether expected chunks/pages from data/questions.json were retrieved (✅) or missed (❌).

Usage:
    python scripts/retrieval_checker.py "What is the primary objective of an attacker in a Control Acquisition Attack (CAA)?"
    python scripts/retrieval_checker.py --id 2
    python scripts/retrieval_checker.py --id 3 --top-k 5 --mode bm25
    python scripts/retrieval_checker.py --interactive
"""
import argparse
import io
import json
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    QUESTIONS_PATH,
    CHUNKS_PATH,
    INDEX_PATH,
    DEFAULT_TOP_K,
)
from app.rag_engine import RAGEngine


def load_questions() -> List[Dict[str, Any]]:
    if not QUESTIONS_PATH.exists():
        return []
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def find_question_in_dataset(query: str, questions: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    norm_query = query.strip().lower()
    for q in questions:
        if q.get("question", "").strip().lower() == norm_query:
            return q
    # Substring match fallback
    for q in questions:
        if norm_query in q.get("question", "").lower() or q.get("question", "").lower() in norm_query:
            return q
    return None


def inspect_query(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    mode: str = "hybrid",
    q_data: Optional[Dict[str, Any]] = None,
    engine: Optional[RAGEngine] = None,
):
    if engine is None:
        engine = RAGEngine()

    questions = load_questions()
    if q_data is None and questions:
        q_data = find_question_in_dataset(query, questions)

    print("\n" + "=" * 78)
    print(f"🔍 RETRIEVAL CHECKER: {query}")
    print("=" * 78)

    expected_pages = set()
    category = "custom / ad-hoc"
    sub_type = "N/A"
    difficulty = "N/A"
    is_priority = False

    if q_data:
        q_id = q_data.get("id", "?")
        category = q_data.get("category", "unknown")
        sub_type = q_data.get("sub_type", "N/A")
        difficulty = q_data.get("difficulty", "N/A")
        is_priority = q_data.get("priority", False)
        expected_chunks = q_data.get("expected_chunks")
        if expected_chunks:
            for chk in expected_chunks:
                p = chk.get("page")
                if isinstance(p, list):
                    expected_pages.update(p)
                elif p is not None:
                    expected_pages.add(p)
        elif q_data.get("page"):
            p = q_data["page"]
            if isinstance(p, list):
                expected_pages.update(p)
            else:
                expected_pages.add(p)

        print(f"📋 Dataset Match: Question #{q_id} | Category: [{category.upper()}] | Sub-type: [{sub_type}]")
        print(f"⭐ Priority: {is_priority} | Difficulty: {difficulty}")
        if expected_pages:
            print(f"🎯 Expected Page(s): {sorted(list(expected_pages))}")
        elif category in ("out-of-scope", "ambiguous"):
            print(f"🎯 Expected Behavior: Corpus Refusal / Ambiguity Warning (no specific page)")
    else:
        print("ℹ️ Note: Ad-hoc query (not found in data/questions.json)")

    print(f"⚙️ Retrieval Mode: {mode.upper()} | Top-K: {top_k}\n" + "-" * 78)

    # Execute retrieval
    results = []
    if mode == "bm25":
        results = engine.retriever.bm25_search(query, top_k=top_k)
    elif mode == "dense":
        if engine.vector_store.is_indexed():
            results = engine.vector_store.search(query, top_k=top_k)
        else:
            print("⚠️ FAISS vector index not found on disk. Falling back to BM25 search.")
            results = engine.retriever.bm25_search(query, top_k=top_k)
    else:  # hybrid
        if engine.vector_store.is_indexed():
            results = engine.retriever.retrieve(query, top_k=top_k, use_hybrid=True)
        else:
            print("⚠️ FAISS vector index not found on disk. Running BM25 search as fallback.")
            results = engine.retriever.bm25_search(query, top_k=top_k)

    retrieved_pages = [c.get("page") for c in results]
    retrieved_page_set = set(retrieved_pages)

    # Display results
    if not results:
        print("❌ No chunks retrieved!")
    else:
        for idx, chunk in enumerate(results, start=1):
            pg = chunk.get("page", "?")
            cid = chunk.get("chunk_id", f"c_{idx}")
            score_txt = []
            if chunk.get("score") is not None:
                score_txt.append(f"VecSim: {chunk['score']:.4f}")
            if chunk.get("rrf_score") is not None:
                score_txt.append(f"RRF: {chunk['rrf_score']:.5f}")
            if chunk.get("bm25_score") is not None:
                score_txt.append(f"BM25: {chunk['bm25_score']:.2f}")

            scores_str = " | ".join(score_txt) if score_txt else "Score: N/A"
            hit_marker = "🎯" if pg in expected_pages else "  "

            print(f"{hit_marker} [{idx}] Chunk: {cid} | Page: {pg} | {scores_str}")
            txt_preview = chunk.get("text", "").replace("\n", " ")[:200]
            print(f"     \"{txt_preview}...\"\n")

    # Evaluation judgment
    print("-" * 78)
    if expected_pages:
        overlap = expected_pages.intersection(retrieved_page_set)
        if overlap:
            print(f"✅ RETRIEVAL HIT! Found expected page(s): {sorted(list(overlap))} in top-{top_k}.")
            if len(overlap) < len(expected_pages):
                missing = expected_pages - overlap
                print(f"⚠️ Partial hit: Missing expected page(s): {sorted(list(missing))}")
        else:
            print(f"❌ RETRIEVAL MISS! None of the expected pages {sorted(list(expected_pages))} were in retrieved pages: {retrieved_pages}.")
    elif category == "out-of-scope":
        print("🛡️ Out-of-scope question: Passages retrieved should ideally have low similarity scores.")
    elif category == "ambiguous":
        print("❓ Ambiguous question: Multiple diverse topics should be captured.")
    print("=" * 78 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Epic-Inc RAG Retrieval Checker & Inspector Tool")
    parser.add_argument("query", nargs="?", type=str, help="Question string to inspect")
    parser.add_argument("--id", type=int, default=None, help="Question ID from data/questions.json (1 to 45)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"Number of chunks to retrieve (default {DEFAULT_TOP_K})")
    parser.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid", help="Retrieval algorithm")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive CLI prompt")

    args = parser.parse_args()
    questions = load_questions()
    engine = RAGEngine()

    if args.interactive:
        print("\n=== EPIC-INC INTERACTIVE RETRIEVAL CHECKER ===")
        print("Type a question to inspect (or 'exit' to quit, or '#id' e.g. '#2'):\n")
        while True:
            try:
                line = input("Question > ").strip()
                if not line or line.lower() in ("exit", "quit", "q"):
                    break
                if line.startswith("#"):
                    try:
                        qid = int(line[1:])
                        match_q = next((q for q in questions if q.get("id") == qid), None)
                        if match_q:
                            inspect_query(match_q["question"], top_k=args.top_k, mode=args.mode, q_data=match_q, engine=engine)
                        else:
                            print(f"Question with ID {qid} not found.")
                    except ValueError:
                        print("Invalid ID format.")
                else:
                    inspect_query(line, top_k=args.top_k, mode=args.mode, engine=engine)
            except (KeyboardInterrupt, EOFError):
                break
        return

    if args.id is not None:
        match_q = next((q for q in questions if q.get("id") == args.id), None)
        if match_q:
            inspect_query(match_q["question"], top_k=args.top_k, mode=args.mode, q_data=match_q, engine=engine)
        else:
            print(f"Error: Question ID {args.id} not found in {QUESTIONS_PATH}")
            sys.exit(1)
        return

    if args.query:
        inspect_query(args.query, top_k=args.top_k, mode=args.mode, engine=engine)
        return

    # Default fallback demo if no arguments provided
    default_q = "What is the primary objective of an attacker in a Control Acquisition Attack (CAA)?"
    print("No query specified. Running default test query:")
    inspect_query(default_q, top_k=args.top_k, mode=args.mode, engine=engine)


if __name__ == "__main__":
    main()
