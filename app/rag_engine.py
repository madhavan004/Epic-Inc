"""
RAG Engine module.
Orchestrates retrieval, prompt construction, OpenAI gpt-4o-mini generation, citation generation, and cost tracking.
"""
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import tiktoken
from openai import OpenAI

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    CHAT_MODEL,
    COST_GPT4O_MINI_INPUT_1K,
    COST_GPT4O_MINI_OUTPUT_1K,
    COST_EMBEDDING_PER_1K,
    DEFAULT_TOP_K,
    SIMILARITY_THRESHOLD,
    get_openai_api_key,
)
from app.retriever import HybridRetriever
from app.vector_store import VectorStore


SYSTEM_PROMPT = """You are an expert, highly knowledgeable AI research assistant specialized in the textbook:
"Unmanned Aircraft Systems in the Cyber Domain: Protecting USA's Advanced Air Assets" (2nd Edition, 2019) by R.K. Nichols et al.

Your job is to answer the user's question accurately and objectively, strictly grounded in the provided context passages.

Guidelines:
1. Grounding & Citations:
   - Base your answer solely on the provided Context chunks.
   - For every claim, fact, or concept you mention, cite the source document and page number in brackets, for example: [9781944548155.pdf, p. 182] or [p. 182].
   - If multiple pages contain relevant details, cite all relevant pages.

2. Out-of-Scope Questions:
   - If the user's question asks about general real-world topics, trivia, weather, general programming, sports, or topics completely unrelated to the provided document context, you MUST politely decline and state:
     "I don't have information about this in the provided documents."
   - Do NOT attempt to answer out-of-scope questions using external world knowledge.

3. On-Topic but Missing/Unanswerable:
   - If the question is about drones or cybersecurity but the specific detail requested is not present in the provided context, state clearly that the provided corpus does not contain this specific information.

4. Ambiguous Questions:
   - If the question is very vague or ambiguous (e.g. "Tell me about the requirements", "What are the rules?"), provide a brief high-level overview of what requirements/rules are discussed in the text and offer specific sections the user can ask about.

5. Tone:
   - Be concise, precise, clear, and professional.
"""


class RAGEngine:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or get_openai_api_key()
        self.vector_store = VectorStore(api_key=self.api_key)
        self.retriever = HybridRetriever(self.vector_store)
        self._tokenizer = None
        self.total_cost_usd = 0.0
        self.query_history: List[Dict[str, Any]] = []

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            try:
                self._tokenizer = tiktoken.encoding_for_model(CHAT_MODEL)
            except Exception:
                self._tokenizer = tiktoken.get_encoding("cl100k_base")
        return self._tokenizer

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def set_api_key(self, key: str):
        self.api_key = key.strip()
        self.vector_store.set_api_key(self.api_key)

    def calculate_cost(self, prompt_tokens: int, completion_tokens: int, query_tokens: int = 0) -> float:
        cost = (
            (query_tokens / 1000.0) * COST_EMBEDDING_PER_1K
            + (prompt_tokens / 1000.0) * COST_GPT4O_MINI_INPUT_1K
            + (completion_tokens / 1000.0) * COST_GPT4O_MINI_OUTPUT_1K
        )
        return cost

    def format_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks into clean numbered context blocks for LLM."""
        if not chunks:
            return "No relevant context found."

        context_parts = []
        for i, chunk in enumerate(chunks, start=1):
            source = chunk.get("source", "9781944548155.pdf")
            page = chunk.get("page", "?")
            chunk_id = chunk.get("chunk_id", f"chunk_{i}")
            text = chunk.get("text", "").strip()
            part = f"--- [Passage {i}] Document: {source} | Page: {page} | ID: {chunk_id} ---\n{text}\n"
            context_parts.append(part)

        return "\n".join(context_parts)

    def query(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        use_hybrid: bool = True,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        """
        Process a user question through the RAG pipeline.
        Returns answer, citations, retrieved chunks, latency, token count, and cost.
        """
        start_time = time.time()
        question = question.strip()
        if not question:
            return {
                "answer": "Please enter a question.",
                "sources": [],
                "chunks": [],
                "latency_sec": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
            }

        # 1. Retrieve relevant chunks
        t_retrieval_start = time.time()
        retrieved_chunks = self.retriever.retrieve(
            question, top_k=top_k, use_hybrid=use_hybrid
        )
        retrieval_latency = time.time() - t_retrieval_start

        # Check if any chunk meets the similarity threshold
        max_score = 0.0
        for c in retrieved_chunks:
            score = c.get("score", 0.0)
            if score > max_score:
                max_score = score

        # 2. Build Prompt
        context_str = self.format_context(retrieved_chunks)
        user_prompt = f"Context:\n{context_str}\n\nQuestion:\n{question}\n\nAnswer (with document and page citations):"

        # 3. Call OpenAI gpt-4o-mini
        query_tokens = self.count_tokens(question)
        prompt_tokens_est = self.count_tokens(SYSTEM_PROMPT) + self.count_tokens(user_prompt)

        try:
            response = self.vector_store.client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=800,
            )
            answer = response.choices[0].message.content.strip()
            usage = response.usage
            prompt_tokens = usage.prompt_tokens if usage else prompt_tokens_est
            completion_tokens = usage.completion_tokens if usage else self.count_tokens(answer)
        except Exception as e:
            answer = f"Error generating response: {str(e)}"
            prompt_tokens = prompt_tokens_est
            completion_tokens = 0

        total_latency = time.time() - start_time
        cost = self.calculate_cost(prompt_tokens, completion_tokens, query_tokens)
        self.total_cost_usd += cost

        # Extract unique citations (source + page)
        sources_list = []
        seen_citations = set()
        for chunk in retrieved_chunks:
            src = chunk.get("source", "9781944548155.pdf")
            pg = chunk.get("page", 1)
            citation_key = (src, pg)
            if citation_key not in seen_citations:
                seen_citations.add(citation_key)
                sources_list.append({"source": src, "page": pg})

        result = {
            "question": question,
            "answer": answer,
            "sources": sources_list,
            "chunks": retrieved_chunks,
            "latency_sec": round(total_latency, 3),
            "retrieval_latency_sec": round(retrieval_latency, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": round(cost, 6),
            "total_accumulated_cost_usd": round(self.total_cost_usd, 6),
        }

        self.query_history.append(result)
        return result
