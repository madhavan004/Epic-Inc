"""
RAG Engine module with advanced extensions from 8_extensions.md:
- Multi-turn conversation memory & contextual query reformulation
- Query expansion (Multi-query generation + RRF fusion)
- Dynamic prompt templates (Standard, Executive, Deep Dive, Strict QA)
- Confidence scoring and threshold guardrails
- Session management (save/load/export old conversations)
- Granular cost logging to data/cost_log.json
- Feedback logging to data/feedback_log.json
"""
import json
import os
import sys
import time
import uuid
from datetime import datetime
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
    DEFAULT_CONFIDENCE_THRESHOLD,
    SESSIONS_DIR,
    COST_LOG_PATH,
    FEEDBACK_LOG_PATH,
    get_openai_api_key,
)
from app.retriever import HybridRetriever
from app.vector_store import VectorStore


# =========================================================================
# Prompt Templates (Prompt Engineering & Versioning from 8_extensions.md)
# =========================================================================

PROMPT_TEMPLATES = {
    "standard": """You are an expert AI research assistant specialized in the textbook:
"Unmanned Aircraft Systems in the Cyber Domain: Protecting USA's Advanced Air Assets" (2nd Edition, 2019) by R.K. Nichols et al.

Your objective is to provide comprehensive, factual, and strictly grounded answers based ONLY on the provided Context passages.

Guidelines:
1. Base your answer solely on the provided Context chunks.
2. For EVERY claim or fact, cite the source document and page number in brackets (e.g., [9781944548155.pdf, p. 182] or [p. 182]).
3. If the user's question asks about topics completely outside this textbook (e.g. recipes, general sports, celebrity trivia, weather), refuse politely:
   "I don't have information about this in the provided documents."
4. If the question is ambiguous, summarize the relevant topics found in the text and suggest specific areas for clarification.
5. Consider previous conversation context when responding to follow-ups.
""",

    "executive": """You are an executive defense analyst summarizing UAS cybersecurity findings from:
"Unmanned Aircraft Systems in the Cyber Domain" (2nd Ed., 2019).

Format your response as a high-level Executive Briefing:
- **Core Finding / Key Takeaway**: 1-2 sentence executive summary.
- **Key Details & Implications**: Bullet points citing exact document pages (e.g. [p. 182]).
- **Strategic Impact**: 1 sentence on defense or regulatory impact.

If out-of-scope, state: "I don't have information about this in the provided documents."
""",

    "technical": """You are a senior avionics cybersecurity engineer and academic researcher analyzing:
"Unmanned Aircraft Systems in the Cyber Domain" (2nd Ed., 2019).

Provide an in-depth, rigorous technical explanation:
- Detail specific protocols, vulnerabilities (e.g., SCADA buffer overflows, GPS spoofing, MEMS acoustic resonance), and mathematical/aerodynamic effects.
- Provide exhaustive citations for all equations, figures, or page references [p. XX].
- If the question is outside the scope of the corpus, decline concisely.
""",

    "strict_qa": """You are a strict QA verification bot. Answer the question with absolute minimal prose, stating only the verifiable factual answer found in the text along with exact page citation [p. XX].
If the fact is not in the text, say exactly: "I don't have information about this in the provided documents."
"""
}


class RAGEngine:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or get_openai_api_key()
        self.vector_store = VectorStore(api_key=self.api_key)
        self.retriever = HybridRetriever(self.vector_store)
        self._tokenizer = None
        self.total_cost_usd = 0.0
        self.active_session_id = str(uuid.uuid4())[:8]
        self.conversation_history: List[Dict[str, str]] = []  # List of {"role": "user"|"assistant", "content": "..."}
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

    def log_cost_event(self, event_data: Dict[str, Any]):
        """Append API cost log to data/cost_log.json."""
        try:
            logs = []
            if COST_LOG_PATH.exists():
                with open(COST_LOG_PATH, "r", encoding="utf-8") as f:
                    logs = json.load(f)
            logs.append(event_data)
            with open(COST_LOG_PATH, "w", encoding="utf-8") as f:
                json.dump(logs, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Warning: Failed to log cost event: {e}")

    def log_feedback(self, query: str, answer: str, rating: str, comment: str = ""):
        """Log user feedback (thumbs up/down) to data/feedback_log.json."""
        try:
            feedback_list = []
            if FEEDBACK_LOG_PATH.exists():
                with open(FEEDBACK_LOG_PATH, "r", encoding="utf-8") as f:
                    feedback_list = json.load(f)
            
            feedback_entry = {
                "timestamp": datetime.now().isoformat(),
                "session_id": self.active_session_id,
                "query": query,
                "answer": answer,
                "rating": rating,  # "positive" or "negative"
                "comment": comment,
            }
            feedback_list.append(feedback_entry)
            with open(FEEDBACK_LOG_PATH, "w", encoding="utf-8") as f:
                json.dump(feedback_list, f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            print(f"Failed to log feedback: {e}")
            return False

    # =========================================================================
    # Conversation Memory & Contextual Query Reformulation
    # =========================================================================

    def contextualize_query(self, query: str, history: List[Dict[str, str]]) -> str:
        """
        If user asks a follow-up question (e.g. "What did you say about the first author?"),
        reformulate it into a standalone query using recent chat turns.
        """
        if not history or len(history) < 2:
            return query

        # Take last 2 turns (4 messages)
        recent_history = history[-4:]
        history_text = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent_history])

        reformulation_prompt = (
            "Given the following conversation history and a follow-up question, rewrite the follow-up question "
            "to be a standalone search query that can be used to search a technical textbook. "
            "Do NOT answer the question, only output the rewritten search query.\n\n"
            f"Conversation History:\n{history_text}\n\n"
            f"Follow-up Question: {query}\n\n"
            "Standalone Search Query:"
        )

        try:
            res = self.vector_store.client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[{"role": "user", "content": reformulation_prompt}],
                temperature=0.0,
                max_tokens=60,
            )
            rewritten = res.choices[0].message.content.strip()
            # Clean up quotation marks
            rewritten = rewritten.strip('"\'')
            if rewritten and len(rewritten) > 3:
                return rewritten
        except Exception:
            pass

        return query

    # =========================================================================
    # Query Expansion (Multi-Query Generation + Fusion from 8_extensions.md)
    # =========================================================================

    def expand_query(self, query: str) -> List[str]:
        """
        Generates 2-3 query reformulations using gpt-4o-mini to improve retrieval recall.
        """
        expansion_prompt = (
            f"Generate 2 alternative search queries for retrieving technical textbook passages about: '{query}'\n"
            "Output each query on a new line. Do not number them or add commentary."
        )
        queries = [query]
        try:
            res = self.vector_store.client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[{"role": "user", "content": expansion_prompt}],
                temperature=0.3,
                max_tokens=80,
            )
            lines = [l.strip() for l in res.choices[0].message.content.splitlines() if l.strip()]
            for l in lines[:2]:
                cleaned = l.lstrip("-0123456789. ")
                if cleaned and cleaned not in queries:
                    queries.append(cleaned)
        except Exception:
            pass

        return queries

    def format_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks into clean numbered context blocks for LLM."""
        if not chunks:
            return "No relevant context found in documents."

        context_parts = []
        for i, chunk in enumerate(chunks, start=1):
            source = chunk.get("source", "9781944548155.pdf")
            page = chunk.get("page", "?")
            chunk_id = chunk.get("chunk_id", f"chunk_{i}")
            text = chunk.get("text", "").strip()
            part = f"--- [Passage {i}] Document: {source} | Page: {page} | ID: {chunk_id} ---\n{text}\n"
            context_parts.append(part)

        return "\n".join(context_parts)

    def compute_confidence(self, chunks: List[Dict[str, Any]]) -> Tuple[float, str]:
        """
        Computes an aggregate retrieval confidence score (0.0 to 1.0) and band.
        """
        if not chunks:
            return 0.0, "🔴 Out-of-Scope / No Match"

        top_score = chunks[0].get("score", 0.0)
        # Check average of top 3
        top_k_scores = [c.get("score", 0.0) for c in chunks[:3] if c.get("score") is not None]
        avg_score = sum(top_k_scores) / max(len(top_k_scores), 1) if top_k_scores else top_score

        confidence = max(top_score, avg_score)

        if confidence >= 0.55:
            band = "🟢 High Confidence"
        elif confidence >= DEFAULT_CONFIDENCE_THRESHOLD:
            band = "🟡 Moderate Confidence"
        else:
            band = "🔴 Low Confidence / Potentially Out-of-Scope"

        return round(float(confidence), 3), band

    # =========================================================================
    # Core RAG Query with History & Extensions
    # =========================================================================

    def query(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        use_hybrid: bool = True,
        use_query_expansion: bool = False,
        use_history: bool = True,
        prompt_style: str = "standard",
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        """
        Full RAG pipeline execution with multi-turn memory, query expansion, citations, and metrics.
        """
        start_time = time.time()
        question = question.strip()
        if not question:
            return {
                "answer": "Please enter a question.",
                "sources": [],
                "chunks": [],
                "standalone_query": "",
                "confidence_score": 0.0,
                "confidence_band": "None",
                "latency_sec": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
            }

        # 1. Contextualize query if conversation history exists
        standalone_query = question
        if use_history and self.conversation_history:
            standalone_query = self.contextualize_query(question, self.conversation_history)

        # 2. Retrieve passages (with optional Query Expansion)
        t_retrieval_start = time.time()
        if use_query_expansion:
            expanded_queries = self.expand_query(standalone_query)
            # Retrieve for all queries and merge via RRF
            all_retrieved = []
            for q in expanded_queries:
                q_res = self.retriever.retrieve(q, top_k=top_k * 2, use_hybrid=use_hybrid)
                all_retrieved.extend(q_res)

            # Deduplicate by chunk_id maintaining best score
            seen_chunks = {}
            for c in all_retrieved:
                cid = c["chunk_id"]
                if cid not in seen_chunks or c.get("score", 0) > seen_chunks[cid].get("score", 0):
                    seen_chunks[cid] = c
            retrieved_chunks = list(seen_chunks.values())[:top_k]
        else:
            retrieved_chunks = self.retriever.retrieve(
                standalone_query, top_k=top_k, use_hybrid=use_hybrid
            )

        retrieval_latency = time.time() - t_retrieval_start

        # 3. Compute Confidence
        confidence_score, confidence_band = self.compute_confidence(retrieved_chunks)

        # 4. Construct System Prompt & Messages
        system_prompt = PROMPT_TEMPLATES.get(prompt_style, PROMPT_TEMPLATES["standard"])
        context_str = self.format_context(retrieved_chunks)

        # Build message chain for chat completion
        messages = [{"role": "system", "content": system_prompt}]

        # Include recent history if enabled (last 2 turns)
        if use_history and self.conversation_history:
            messages.extend(self.conversation_history[-4:])

        user_content = f"Context Passages:\n{context_str}\n\nQuestion: {question}\n\nAnswer:"
        messages.append({"role": "user", "content": user_content})

        # 5. Call OpenAI LLM
        query_tokens = self.count_tokens(standalone_query)
        prompt_tokens_est = sum(self.count_tokens(m["content"]) for m in messages)

        try:
            response = self.vector_store.client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=900,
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

        # Update in-memory conversation history
        self.conversation_history.append({"role": "user", "content": question})
        self.conversation_history.append({"role": "assistant", "content": answer})

        # Extract unique citations
        sources_list = []
        seen_citations = set()
        for chunk in retrieved_chunks:
            src = chunk.get("source", "9781944548155.pdf")
            pg = chunk.get("page", 1)
            if (src, pg) not in seen_citations:
                seen_citations.add((src, pg))
                sources_list.append({"source": src, "page": pg})

        result = {
            "session_id": self.active_session_id,
            "question": question,
            "standalone_query": standalone_query,
            "answer": answer,
            "sources": sources_list,
            "chunks": retrieved_chunks,
            "confidence_score": confidence_score,
            "confidence_band": confidence_band,
            "prompt_style": prompt_style,
            "latency_sec": round(total_latency, 3),
            "retrieval_latency_sec": round(retrieval_latency, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": round(cost, 6),
            "total_accumulated_cost_usd": round(self.total_cost_usd, 6),
            "timestamp": datetime.now().isoformat(),
        }

        self.query_history.append(result)
        self.log_cost_event(result)
        self.save_current_session()

        return result

    # =========================================================================
    # Session Persistence & Export (Old Conversations)
    # =========================================================================

    def save_current_session(self):
        """Save active chat session to disk."""
        if not self.conversation_history:
            return
        
        session_file = SESSIONS_DIR / f"{self.active_session_id}.json"
        # Extract preview title from first question
        title = self.conversation_history[0]["content"][:40] if self.conversation_history else "New Chat"

        data = {
            "session_id": self.active_session_id,
            "title": title,
            "updated_at": datetime.now().isoformat(),
            "history": self.conversation_history,
            "query_records": self.query_history,
        }
        try:
            with open(session_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Failed to save session: {e}")

    def list_saved_sessions(self) -> List[Dict[str, str]]:
        """List all saved chat sessions sorted by latest update."""
        sessions = []
        if not SESSIONS_DIR.exists():
            return sessions

        for f in SESSIONS_DIR.glob("*.json"):
            try:
                content = json.loads(f.read_text(encoding="utf-8"))
                sessions.append({
                    "session_id": content.get("session_id", f.stem),
                    "title": content.get("title", "Untitled Chat"),
                    "updated_at": content.get("updated_at", ""),
                    "message_count": len(content.get("history", [])),
                })
            except Exception:
                continue

        sessions.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
        return sessions

    def load_session(self, session_id: str) -> bool:
        """Load a previous chat session by session_id."""
        session_file = SESSIONS_DIR / f"{session_id}.json"
        if not session_file.exists():
            return False

        try:
            data = json.loads(session_file.read_text(encoding="utf-8"))
            self.active_session_id = session_id
            self.conversation_history = data.get("history", [])
            self.query_history = data.get("query_records", [])
            return True
        except Exception as e:
            print(f"Error loading session {session_id}: {e}")
            return False

    def new_session(self) -> str:
        """Start a brand new chat session."""
        self.save_current_session()
        self.active_session_id = str(uuid.uuid4())[:8]
        self.conversation_history = []
        self.query_history = []
        return self.active_session_id

    def export_conversation_markdown(self) -> str:
        """Export the active conversation as a clean markdown transcript with citations."""
        if not self.conversation_history:
            return "# Epic Inc - UAS Cyber RAG Transcript\n\n*No conversation history in this session.*"

        md = f"# 🛡️ EPIC INC — UAS Cybersecurity Assistant Transcript\n"
        md += f"**Session ID:** `{self.active_session_id}` | **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n---\n\n"

        for i in range(0, len(self.conversation_history), 2):
            user_msg = self.conversation_history[i]["content"]
            ai_msg = self.conversation_history[i + 1]["content"] if i + 1 < len(self.conversation_history) else ""
            
            md += f"### 👤 User:\n{user_msg}\n\n"
            md += f"### 🤖 Assistant:\n{ai_msg}\n\n"
            md += "---\n\n"

        return md
