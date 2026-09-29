"""
Hybrid Retriever module.
Combines FAISS dense vector search and BM25 sparse keyword search using Reciprocal Rank Fusion (RRF).
"""
import re
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

from rank_bm25 import BM25Okapi

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DEFAULT_TOP_K
from app.vector_store import VectorStore


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric words."""
    return re.findall(r"\b\w+\b", text.lower())


class HybridRetriever:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.bm25: Optional[BM25Okapi] = None
        self._corpus_tokenized: List[List[str]] = []
        self._init_bm25()

    def _init_bm25(self):
        """Initialize BM25 index on the vector store chunks."""
        if not self.vector_store.chunks:
            if not self.vector_store.load_chunks_only():
                if self.vector_store.is_indexed():
                    self.vector_store.load()

        if self.vector_store.chunks:
            print("Initializing BM25 index over chunks...")
            self._corpus_tokenized = [
                tokenize_for_bm25(c["text"]) for c in self.vector_store.chunks
            ]
            self.bm25 = BM25Okapi(self._corpus_tokenized)
            print("BM25 index initialized successfully.")

    def bm25_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Perform BM25 keyword search."""
        if self.bm25 is None:
            self._init_bm25()
            if self.bm25 is None:
                return []

        tokenized_query = tokenize_for_bm25(query)
        if not tokenized_query:
            return []

        doc_scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(doc_scores)), key=lambda i: doc_scores[i], reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            score = float(doc_scores[idx])
            if score <= 0:
                continue
            chunk = dict(self.vector_store.chunks[idx])
            chunk["bm25_score"] = score
            results.append(chunk)

        return results

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        use_hybrid: bool = True,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks using Vector Search or Hybrid (Vector + BM25 RRF).
        """
        # Dense vector search
        dense_results = self.vector_store.search(query, top_k=top_k * 2)

        if not use_hybrid:
            return dense_results[:top_k]

        # BM25 sparse search
        bm25_results = self.bm25_search(query, top_k=top_k * 2)

        # Reciprocal Rank Fusion (RRF)
        # RRF_Score = sum(1 / (k + rank_i))
        rrf_scores = {}
        chunk_map = {}

        # Rank from dense results
        for rank, chunk in enumerate(dense_results, start=1):
            c_id = chunk["chunk_id"]
            chunk_map[c_id] = chunk
            rrf_scores[c_id] = rrf_scores.get(c_id, 0.0) + (1.0 / (rrf_k + rank))

        # Rank from BM25 results
        for rank, chunk in enumerate(bm25_results, start=1):
            c_id = chunk["chunk_id"]
            if c_id not in chunk_map:
                chunk_map[c_id] = chunk
            rrf_scores[c_id] = rrf_scores.get(c_id, 0.0) + (1.0 / (rrf_k + rank))

        # Sort by final RRF score
        sorted_chunk_ids = sorted(
            rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True
        )

        final_results = []
        for cid in sorted_chunk_ids[:top_k]:
            chunk = dict(chunk_map[cid])
            chunk["rrf_score"] = rrf_scores[cid]
            final_results.append(chunk)

        return final_results
