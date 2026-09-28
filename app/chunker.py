"""
Document chunking module for RAG application.
Extracts clean, context-preserving text chunks from corpus.json.
"""
import json
import re
from pathlib import Path
from typing import List, Dict, Any

import sys

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    CORPUS_PATH,
    CHUNKS_PATH,
    CHUNK_SIZE_CHARS,
    CHUNK_OVERLAP_CHARS,
    MIN_CHUNK_CHARS,
)


def split_text_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> List[str]:
    """
    Split text into overlapping chunks while trying to preserve sentence boundaries.
    """
    text = text.strip()
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    # Split into paragraphs or sentences
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current_chunk = []
    current_len = 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        
        sent_len = len(sent)
        if current_len + sent_len + 1 > chunk_size and current_chunk:
            chunk_text = " ".join(current_chunk).strip()
            if len(chunk_text) >= MIN_CHUNK_CHARS:
                chunks.append(chunk_text)
            
            # Keep overlap sentences from the end of current_chunk
            overlap_chunk = []
            overlap_len = 0
            for prev_sent in reversed(current_chunk):
                if overlap_len + len(prev_sent) + 1 <= overlap:
                    overlap_chunk.insert(0, prev_sent)
                    overlap_len += len(prev_sent) + 1
                else:
                    break
            
            current_chunk = overlap_chunk
            current_len = overlap_len

        current_chunk.append(sent)
        current_len += sent_len + 1

    if current_chunk:
        chunk_text = " ".join(current_chunk).strip()
        if len(chunk_text) >= MIN_CHUNK_CHARS:
            chunks.append(chunk_text)

    # Fallback if sentence splitting produced nothing or only 1 giant chunk
    if not chunks and len(text) >= MIN_CHUNK_CHARS:
        step = max(1, chunk_size - overlap)
        for i in range(0, len(text), step):
            sub = text[i:i + chunk_size].strip()
            if len(sub) >= MIN_CHUNK_CHARS:
                chunks.append(sub)

    return chunks


def build_chunks(
    corpus_path: Path = CORPUS_PATH,
    output_path: Path = CHUNKS_PATH,
    chunk_size: int = CHUNK_SIZE_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> List[Dict[str, Any]]:
    """
    Loads corpus.json, segments all document pages into chunks, and saves to chunks.json.
    """
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found at: {corpus_path}")

    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    all_chunks = []
    global_chunk_idx = 0

    for entry in corpus:
        source = entry.get("source", "unknown")
        page = entry.get("page", 1)
        raw_text = entry.get("text", "")

        if len(raw_text.strip()) < MIN_CHUNK_CHARS:
            continue

        page_chunks = split_text_into_chunks(raw_text, chunk_size, overlap)

        for c_idx, chunk_text in enumerate(page_chunks):
            global_chunk_idx += 1
            chunk_obj = {
                "chunk_id": f"{source}_p{page}_c{c_idx + 1}",
                "global_id": global_chunk_idx - 1,
                "source": source,
                "page": page,
                "char_count": len(chunk_text),
                "text": chunk_text,
            }
            all_chunks.append(chunk_obj)

    # Save to disk
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    total_chars = sum(c["char_count"] for c in all_chunks)
    avg_chars = total_chars // max(len(all_chunks), 1)
    print(f"=== Chunking Complete ===")
    print(f"Total source pages processed: {len(corpus)}")
    print(f"Total chunks created: {len(all_chunks)}")
    print(f"Total characters: {total_chars:,}")
    print(f"Average characters/chunk: {avg_chars}")
    print(f"Saved chunks to: {output_path}")

    return all_chunks


if __name__ == "__main__":
    build_chunks()
