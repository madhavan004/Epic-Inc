"""
Vector Store and FAISS indexing module.
Uses OpenAI text-embedding-3-small and FAISS IndexFlatIP (Cosine Similarity via L2 normalization).
"""
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import faiss
from openai import OpenAI

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    CHUNKS_PATH,
    INDEX_PATH,
    EMBEDDING_MODEL,
    EMBEDDING_DIM,
    COST_EMBEDDING_PER_1K,
    get_openai_api_key,
)


class VectorStore:
    def __init__(
        self,
        index_path: Path = INDEX_PATH,
        chunks_path: Path = CHUNKS_PATH,
        api_key: Optional[str] = None,
    ):
        self.index_path = Path(index_path)
        self.chunks_path = Path(chunks_path)
        self.api_key = api_key or get_openai_api_key()
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Dict[str, Any]] = []
        self._client: Optional[OpenAI] = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            key = self.api_key or get_openai_api_key()
            if not key:
                raise ValueError("OpenAI API Key is missing. Please provide it or set OPENAI_API_KEY in .env.")
            self._client = OpenAI(api_key=key)
        return self._client

    def set_api_key(self, key: str):
        self.api_key = key.strip()
        self._client = OpenAI(api_key=self.api_key)

    def is_indexed(self) -> bool:
        """Check if index and chunks files exist on disk."""
        return self.index_path.exists() and self.chunks_path.exists()

    def load_chunks_only(self) -> bool:
        """Load chunks from disk if chunks file exists."""
        if not self.chunks_path.exists():
            return False
        try:
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            return True
        except Exception as e:
            print(f"Error loading chunks: {e}")
            return False

    def load(self) -> bool:
        """Load index and chunks from disk if available."""
        if not self.chunks and self.chunks_path.exists():
            self.load_chunks_only()

        if not self.index_path.exists():
            return False

        try:
            print(f"Loading FAISS index from {self.index_path}...")
            self.index = faiss.read_index(str(self.index_path))
            print(f"Loaded {len(self.chunks)} chunks and FAISS index with {self.index.ntotal} vectors.")
            return True
        except Exception as e:
            print(f"Error loading index: {e}")
            return False

    def embed_texts(self, texts: List[str], batch_size: int = 100) -> np.ndarray:
        """Embed a list of text strings using OpenAI text-embedding-3-small."""
        all_embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_num = (i // batch_size) + 1
            print(f"Embedding batch {batch_num}/{total_batches} ({len(batch)} items)...")
            
            # Replace empty strings with a single space to avoid API error
            clean_batch = [t if t.strip() else " " for t in batch]
            response = self.client.embeddings.create(
                input=clean_batch,
                model=EMBEDDING_MODEL,
            )
            batch_vecs = [item.embedding for item in response.data]
            all_embeddings.extend(batch_vecs)

        embeddings_np = np.array(all_embeddings, dtype=np.float32)
        # Normalize vectors for Cosine Similarity using Inner Product (IndexFlatIP)
        faiss.normalize_L2(embeddings_np)
        return embeddings_np

    def build_and_save(
        self,
        chunks: Optional[List[Dict[str, Any]]] = None,
        progress_callback=None,
    ) -> int:
        """
        Embed all chunks, build FAISS IndexFlatIP, and save to disk.
        """
        if chunks is None:
            if not self.chunks_path.exists():
                raise FileNotFoundError(f"Chunks file {self.chunks_path} not found. Run chunker first.")
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                chunks = json.load(f)

        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        print(f"Building FAISS index for {len(texts)} chunks...")
        if progress_callback:
            progress_callback(0.1, "Starting embedding generation...")

        # Batch embedding
        batch_size = 100
        all_embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_num = (i // batch_size) + 1
            clean_batch = [t if t.strip() else " " for t in batch]
            
            response = self.client.embeddings.create(
                input=clean_batch,
                model=EMBEDDING_MODEL,
            )
            batch_vecs = [item.embedding for item in response.data]
            all_embeddings.extend(batch_vecs)
            
            progress = 0.1 + 0.8 * (batch_num / total_batches)
            if progress_callback:
                progress_callback(progress, f"Embedded batch {batch_num}/{total_batches}...")

        embeddings_np = np.array(all_embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings_np)

        # Build IndexFlatIP
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.index.add(embeddings_np)

        # Save to disk
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))

        with open(self.chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

        if progress_callback:
            progress_callback(1.0, "FAISS index saved successfully.")

        print(f"FAISS index with {self.index.ntotal} vectors saved to {self.index_path}")
        return self.index.ntotal

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Embed query, perform cosine similarity search via FAISS, and return top_k chunks.
        """
        if self.index is None or not self.chunks:
            loaded = self.load()
            if not loaded:
                raise RuntimeError("Vector index not loaded. Please build or load the index first.")

        # Embed query
        response = self.client.embeddings.create(
            input=[query],
            model=EMBEDDING_MODEL,
        )
        query_vec = np.array([response.data[0].embedding], dtype=np.float32)
        faiss.normalize_L2(query_vec)

        # Search top_k
        top_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(score)  # Cosine similarity in [-1, 1], typically [0, 1]
            results.append(chunk)

        return results
