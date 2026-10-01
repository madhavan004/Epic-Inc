"""
Epic Inc — Agentic AI Assistant (Assignment 7)
Autonomous ReAct agent loop built from scratch in raw Python (no LangChain/LlamaIndex).
Features:
- search_corpus: Hybrid FAISS + BM25 retrieval over Nichols UAS Cybersecurity textbook
- calculator: Safe arithmetic evaluation using simpleeval
- quote_exact: Exact page-level text extraction and verification from corpus.json
- send_message: Human-in-the-loop gated Slack/Teams dispatch (MCP client & Webhook fallback)
- Step-by-step trajectory logging to data/agent_trajectories.json
- Self-recovering multi-step reasoning with hard step cap
"""
import json
import math
import os
import sys
import time
import uuid
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import tiktoken
from openai import OpenAI
from simpleeval import SimpleEval

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    CHAT_MODEL,
    CORPUS_PATH,
    CHUNKS_PATH,
    INDEX_PATH,
    AGENT_TRAJECTORIES_PATH,
    AGENT_MAX_STEPS,
    AGENT_TEMPERATURE,
    COST_GPT4O_MINI_INPUT_1K,
    COST_GPT4O_MINI_OUTPUT_1K,
    DEFAULT_TOP_K,
    SLACK_WEBHOOK_URL,
    TEAMS_WEBHOOK_URL,
    MCP_SERVER_COMMAND,
    get_openai_api_key,
)
from app.vector_store import VectorStore
from app.retriever import HybridRetriever


# =========================================================================
# Tool Definitions (OpenAI Function Calling Schema)
# =========================================================================

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
          "name": "search_corpus",
          "description": (
              "Search the textbook 'Unmanned Aircraft Systems in the Cyber Domain' "
              "using hybrid dense FAISS and sparse BM25 retrieval. "
              "Returns relevant text chunks with source filename, page number, and similarity score."
          ),
          "parameters": {
              "type": "object",
              "properties": {
                  "query": {
                      "type": "string",
                      "description": "The search query keywords, acronym, or technical concept to look up.",
                  },
                  "top_k": {
                      "type": "integer",
                      "description": "Number of relevant chunks to retrieve (default: 4, maximum: 8).",
                      "default": 4,
                  },
              },
              "required": ["query"],
          },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Safely evaluate mathematical and arithmetic expressions using simpleeval. "
                "Use this for arithmetic calculations, statistics, percentages, ratios, unit conversions, "
                "and differences between numbers. NEVER perform mental arithmetic for statistics found in the corpus."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to evaluate (e.g., '28 - 9', '(1500 / 667) * 100', '34.5 * 1.8 + 32').",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "quote_exact",
            "description": (
                "Retrieve the full, exact, un-truncated text of a specific page from the textbook corpus (pages 1 to 667). "
                "Use this to verify exact quotes, inspect tables, examine full paragraphs, or check the context "
                "surrounding a search result."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "page": {
                        "type": "integer",
                        "description": "The 1-based page number to inspect (1 to 667).",
                    },
                    "source": {
                        "type": "string",
                        "description": "Document filename (default: '9781944548155.pdf').",
                        "default": "9781944548155.pdf",
                    },
                },
                "required": ["page"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_message",
            "description": (
                "Propose sending an executive brief, cyber alert, or final answer to a Slack or Microsoft Teams channel. "
                "NOTE: External dispatch cannot be undone, so it is gated behind human operator approval (Human-in-the-Loop). "
                "The agent must call this to propose the message, which is staged in the UI for the human to confirm."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "channel": {
                        "type": "string",
                        "description": "Target team channel (e.g. '#defense-briefs', '#cyber-alerts', or 'General').",
                    },
                    "message": {
                        "type": "string",
                        "description": "The synthesized brief, alert, or answer text to be posted.",
                    },
                },
                "required": ["channel", "message"],
            },
        },
    },
]


AGENT_SYSTEM_PROMPT = """You are an autonomous Agentic AI Assistant specialized in UAS Cybersecurity and the textbook:
"Unmanned Aircraft Systems in the Cyber Domain: Protecting USA's Advanced Air Assets" (2nd Ed., 2019) by R.K. Nichols et al.

You have access to 4 specialized tools:
1. `search_corpus`: Search the textbook for concepts, acronyms, vulnerabilities, and page references using hybrid semantic + keyword retrieval.
2. `calculator`: Perform exact mathematical and statistical calculations using simpleeval. NEVER do mental arithmetic for statistics, percentages, differences, or equations.
3. `quote_exact`: Look up the full, exact text of any page (pages 1 to 667) to inspect tables, verify quotes, or read complete paragraphs.
4. `send_message`: Stage an executive brief or alert for dispatch to an external channel (#defense-briefs, etc.). NOTE: Requires human operator approval before sending.

Operational Principles:
- Multi-step Reasoning: Combine tools as needed (e.g., search for figures -> calculate differences -> verify exact quote).
- Resilience & Recovery: If a search returns no relevant passages or incomplete data, reformulate your query with alternative keywords or acronyms and search again.
- Exact Grounding & Citations: Always cite the source document and page number in brackets (e.g. [9781944548155.pdf, p. 182] or [p. 182]).
- Direct Answers: For casual or general questions that need no tools, answer directly.
- Out-of-Scope: If a question is entirely outside the corpus (e.g. cooking recipes, celebrity news), state: "I don't have information about this in the provided documents."
- Human-in-the-Loop: When calling `send_message`, inform the user that the brief has been staged and is awaiting their approval in the UI.
"""


# =========================================================================
# Agentic Assistant Class
# =========================================================================

class AgenticAssistant:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or get_openai_api_key()
        self.vector_store = VectorStore(api_key=self.api_key)
        self.retriever = HybridRetriever(self.vector_store)
        self._client: Optional[OpenAI] = None
        self._corpus_cache: Optional[Dict[Tuple[str, int], str]] = None
        self._tokenizer = None
        self.pending_approval: Optional[Dict[str, Any]] = None
        self.total_cost_usd = 0.0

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
        self.vector_store.set_api_key(self.api_key)

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            try:
                self._tokenizer = tiktoken.encoding_for_model(CHAT_MODEL)
            except Exception:
                self._tokenizer = tiktoken.get_encoding("cl100k_base")
        return self._tokenizer

    # ---------------------------------------------------------------------
    # Corpus Page Cache for `quote_exact`
    # ---------------------------------------------------------------------

    def _load_corpus_cache(self):
        if self._corpus_cache is not None:
            return
        self._corpus_cache = {}
        if CORPUS_PATH.exists():
            try:
                with open(CORPUS_PATH, "r", encoding="utf-8") as f:
                    pages = json.load(f)
                for p in pages:
                    src = p.get("source", "9781944548155.pdf")
                    pg = p.get("page", 1)
                    self._corpus_cache[(src, pg)] = p.get("text", "")
            except Exception as e:
                print(f"Error loading corpus cache: {e}")

    # ---------------------------------------------------------------------
    # Tool Implementations
    # ---------------------------------------------------------------------

    def tool_search_corpus(self, query: str, top_k: int = 4) -> str:
        """Search the corpus using hybrid retrieval with fallback."""
        try:
            top_k = max(1, min(int(top_k), 8))
            results = []

            # Check if vector index is ready
            if self.vector_store.is_indexed():
                results = self.retriever.retrieve(query, top_k=top_k, use_hybrid=True)
            elif self.retriever.bm25 is not None:
                results = self.retriever.bm25_search(query, top_k=top_k)
            else:
                # Fallback to direct chunk keyword matching if index not yet loaded
                if CHUNKS_PATH.exists():
                    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
                        chunks = json.load(f)
                    kw_lower = query.lower().split()
                    matches = []
                    for c in chunks:
                        txt_lower = c.get("text", "").lower()
                        score = sum(1 for kw in kw_lower if kw in txt_lower)
                        if score > 0:
                            matches.append((score, c))
                    matches.sort(key=lambda x: x[0], reverse=True)
                    results = [m[1] for m in matches[:top_k]]

            if not results:
                return (
                    f"No relevant passages found for query '{query}'. "
                    f"Try rephrasing with specific keywords, author names, or military acronyms (e.g. CAA, MEMS, ADS-B, TCAS)."
                )

            formatted_chunks = []
            for i, c in enumerate(results, 1):
                src = c.get("source", "9781944548155.pdf")
                pg = c.get("page", "?")
                score = c.get("score") or c.get("rrf_score") or c.get("bm25_score", 0.0)
                txt = c.get("text", "").strip()
                formatted_chunks.append(
                    f"--- Passage {i} [Source: {src}, Page {pg}] (Relevance Score: {score:.3f}) ---\n{txt}"
                )

            return "\n\n".join(formatted_chunks)

        except Exception as e:
            return f"Error executing search_corpus: {str(e)}"

    def tool_calculator(self, expression: str) -> str:
        """Safely evaluate mathematical expressions using simpleeval."""
        try:
            clean_expr = expression.strip()
            # Safety check: disallow dunder and built-in attributes
            if "__" in clean_expr or "import" in clean_expr or "eval" in clean_expr:
                return "Error: Expression contains disallowed symbols or constructs."

            s = SimpleEval()
            s.functions = {
                "abs": abs,
                "round": round,
                "min": min,
                "max": max,
                "sum": sum,
                "pow": pow,
                "sqrt": math.sqrt,
                "log": math.log,
                "log10": math.log10,
                "ceil": math.ceil,
                "floor": math.floor,
            }
            result = s.eval(clean_expr)

            # Format float nicely
            if isinstance(result, float):
                if result.is_integer():
                    result_str = str(int(result))
                else:
                    result_str = f"{result:.4f}".rstrip("0").rstrip(".")
            else:
                result_str = str(result)

            return f"Calculator Result: {clean_expr} = {result_str}"

        except Exception as e:
            return f"Calculation Error: '{str(e)}'. Please check syntax (e.g., '28 - 9' or '(1200 / 667) * 100')."

    def tool_quote_exact(self, page: int, source: str = "9781944548155.pdf") -> str:
        """Retrieve full exact text of a specified page from corpus.json."""
        self._load_corpus_cache()
        page_num = int(page)

        # Look up exact key
        text = self._corpus_cache.get((source, page_num))
        if text is None:
            # Fallback by page number if source differs
            for (s, p), t in self._corpus_cache.items():
                if p == page_num:
                    text = t
                    source = s
                    break

        if text is None:
            return (
                f"Page {page_num} not found in {source}. "
                f"The textbook corpus contains pages 1 to 667."
            )

        char_len = len(text)
        return (
            f"=== Exact Page Text: {source} (Page {page_num} | {char_len} characters) ===\n\n"
            f"{text}"
        )

    def tool_send_message(self, channel: str, message: str) -> str:
        """
        Stage a message for Slack / Teams dispatch.
        Gated behind Human-in-the-Loop confirmation.
        """
        proposal_id = f"prop_{uuid.uuid4().hex[:6]}"
        self.pending_approval = {
            "proposal_id": proposal_id,
            "channel": channel.strip(),
            "message": message.strip(),
            "status": "pending_approval",
            "created_at": datetime.now().isoformat(),
        }

        return json.dumps({
            "status": "AWAITING_HUMAN_APPROVAL",
            "proposal_id": proposal_id,
            "target_channel": channel,
            "message_length": len(message),
            "preview": message[:180] + ("..." if len(message) > 180 else ""),
            "operator_instruction": (
                "⚠️ External dispatch cannot be executed autonomously. "
                "This message has been staged for the human operator in the Web UI. "
                "Prompt the user to review and click 'Confirm & Send' in the approval panel."
            ),
        })

    def confirm_send_message(self, proposal_id: str, approved: bool) -> Dict[str, Any]:
        """Execute or reject a staged message based on human confirmation."""
        if not self.pending_approval or self.pending_approval.get("proposal_id") != proposal_id:
            return {"success": False, "status": "error", "message": "No matching pending proposal found."}

        channel = self.pending_approval["channel"]
        text_content = self.pending_approval["message"]

        if not approved:
            self.pending_approval["status"] = "rejected_by_human"
            res = {
                "success": False,
                "status": "rejected",
                "channel": channel,
                "message": f"Action cancelled: Human operator rejected posting to {channel}.",
            }
            self.pending_approval = None
            return res

        # Execute dispatch: Webhook or MCP client
        dispatch_status = "simulated"
        error_detail = None

        if SLACK_WEBHOOK_URL:
            try:
                payload = json.dumps({"text": f"*{channel}* — {text_content}"}).encode("utf-8")
                req = urllib.request.Request(
                    SLACK_WEBHOOK_URL,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as response:
                    if response.status == 200:
                        dispatch_status = "slack_webhook_delivered"
            except Exception as e:
                error_detail = f"Slack webhook error: {str(e)}"

        elif TEAMS_WEBHOOK_URL:
            try:
                payload = json.dumps({"text": f"**{channel}**\n\n{text_content}"}).encode("utf-8")
                req = urllib.request.Request(
                    TEAMS_WEBHOOK_URL,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as response:
                    if response.status in (200, 202):
                        dispatch_status = "teams_webhook_delivered"
            except Exception as e:
                error_detail = f"Teams webhook error: {str(e)}"

        else:
            # Simulated delivery mode (fully functional for demo without requiring active external webhook)
            dispatch_status = "simulated_mcp_delivered"

        result = {
            "success": error_detail is None,
            "status": dispatch_status,
            "channel": channel,
            "timestamp": datetime.now().isoformat(),
            "message_preview": text_content[:120] + "...",
            "detail": error_detail or f"Successfully dispatched message to {channel} via {dispatch_status}!",
        }

        self.pending_approval = None
        return result

    # ---------------------------------------------------------------------
    # Autonomous ReAct Agent Loop
    # ---------------------------------------------------------------------

    def run(
        self,
        question: str,
        max_steps: int = AGENT_MAX_STEPS,
        temperature: float = AGENT_TEMPERATURE,
        progress_callback=None,
    ) -> Dict[str, Any]:
        """
        Execute the autonomous agent loop:
        Think -> Act (Tool Call) -> Observe (Tool Result) -> Repeat -> Final Answer.
        """
        start_time = time.time()
        run_id = f"agent_{uuid.uuid4().hex[:8]}"

        trajectory: Dict[str, Any] = {
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "question": question,
            "max_steps": max_steps,
            "steps": [],
            "final_answer": "",
            "pending_approval": None,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "cost_usd": 0.0,
            "latency_sec": 0.0,
            "status": "in_progress",
        }

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        if progress_callback:
            progress_callback(0.1, "Agent initialized. Formulating plan...")

        step_count = 0
        final_answer = ""

        while step_count < max_steps:
            step_count += 1
            if progress_callback:
                progress_callback(
                    0.1 + 0.8 * (step_count / max_steps),
                    f"Agent Step {step_count}/{max_steps}: Thinking and selecting tools...",
                )

            # Call LLM with tool bindings
            response = self.client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                tools=AGENT_TOOLS,
                tool_choice="auto",
                temperature=temperature,
            )

            # Record token usage
            if response.usage:
                p_tok = response.usage.prompt_tokens
                c_tok = response.usage.completion_tokens
                trajectory["total_prompt_tokens"] += p_tok
                trajectory["total_completion_tokens"] += c_tok
                step_cost = (
                    (p_tok / 1000.0) * COST_GPT4O_MINI_INPUT_1K
                    + (c_tok / 1000.0) * COST_GPT4O_MINI_OUTPUT_1K
                )
                trajectory["cost_usd"] += step_cost
                self.total_cost_usd += step_cost

            choice = response.choices[0]
            msg = choice.message

            # Check if model wants to call tools or finish
            if not msg.tool_calls:
                # Model produced final answer
                final_answer = msg.content or ""
                messages.append({"role": "assistant", "content": final_answer})
                
                trajectory["steps"].append({
                    "step": step_count,
                    "thought": "Synthesizing final answer from observations.",
                    "tool_calls": [],
                    "observations": [],
                })
                trajectory["status"] = "completed"
                break

            # The model called one or more tools
            step_record: Dict[str, Any] = {
                "step": step_count,
                "thought": msg.content or "Determined tool execution required for question.",
                "tool_calls": [],
                "observations": [],
            }

            # Append the assistant message with tool calls to conversation
            messages.append(msg)

            # Execute each requested tool
            for tool_call in msg.tool_calls:
                call_id = tool_call.id
                tool_name = tool_call.function.name
                raw_args = tool_call.function.arguments

                try:
                    args = json.loads(raw_args)
                except Exception:
                    args = {}

                step_record["tool_calls"].append({
                    "id": call_id,
                    "name": tool_name,
                    "arguments": args,
                })

                # Execute specific tool
                if tool_name == "search_corpus":
                    output = self.tool_search_corpus(
                        query=args.get("query", ""),
                        top_k=args.get("top_k", DEFAULT_TOP_K),
                    )
                elif tool_name == "calculator":
                    output = self.tool_calculator(
                        expression=args.get("expression", ""),
                    )
                elif tool_name == "quote_exact":
                    output = self.tool_quote_exact(
                        page=args.get("page", 1),
                        source=args.get("source", "9781944548155.pdf"),
                    )
                elif tool_name == "send_message":
                    output = self.tool_send_message(
                        channel=args.get("channel", "General"),
                        message=args.get("message", ""),
                    )
                else:
                    output = f"Unknown tool: {tool_name}"

                step_record["observations"].append({
                    "call_id": call_id,
                    "name": tool_name,
                    "output": output,
                })

                # Append tool observation back to message history
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": str(output),
                })

            trajectory["steps"].append(step_record)

        # If loop reached step cap without producing a final answer, force synthesis
        if not final_answer and trajectory["status"] != "completed":
            if progress_callback:
                progress_callback(0.95, "Step cap reached. Synthesizing final answer...")

            messages.append({
                "role": "user",
                "content": (
                    "You have reached the maximum step limit. "
                    "Synthesize your complete final answer now using all citations and observations gathered so far."
                ),
            })
            fallback_resp = self.client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                temperature=temperature,
            )
            if fallback_resp.usage:
                prompt_tokens = fallback_resp.usage.prompt_tokens
                completion_tokens = fallback_resp.usage.completion_tokens
                trajectory["total_prompt_tokens"] += prompt_tokens
                trajectory["total_completion_tokens"] += completion_tokens
                fallback_cost = (
                    (prompt_tokens / 1000.0) * COST_GPT4O_MINI_INPUT_1K
                    + (completion_tokens / 1000.0) * COST_GPT4O_MINI_OUTPUT_1K
                )
                trajectory["cost_usd"] += fallback_cost
                self.total_cost_usd += fallback_cost
            final_answer = fallback_resp.choices[0].message.content or ""
            trajectory["status"] = "completed_at_cap"

        trajectory["final_answer"] = final_answer
        trajectory["latency_sec"] = round(time.time() - start_time, 2)
        trajectory["pending_approval"] = self.pending_approval

        # Persist trajectory to data/agent_trajectories.json
        self._save_trajectory(trajectory)

        if progress_callback:
            progress_callback(1.0, "Agent execution finished.")

        return trajectory

    # ---------------------------------------------------------------------
    # Trajectory Storage & History
    # ---------------------------------------------------------------------

    def _save_trajectory(self, trajectory: Dict[str, Any]):
        """Append trajectory to data/agent_trajectories.json."""
        try:
            AGENT_TRAJECTORIES_PATH.parent.mkdir(parents=True, exist_ok=True)
            existing = []
            if AGENT_TRAJECTORIES_PATH.exists():
                try:
                    with open(AGENT_TRAJECTORIES_PATH, "r", encoding="utf-8") as f:
                        existing = json.load(f)
                except Exception:
                    existing = []

            existing.append(trajectory)
            # Keep the most recent 100 trajectories
            existing = existing[-100:]

            with open(AGENT_TRAJECTORIES_PATH, "w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving trajectory: {e}")

    @staticmethod
    def load_recent_trajectories(limit: int = 20) -> List[Dict[str, Any]]:
        """Load recent agent runs for inspection in UI."""
        if not AGENT_TRAJECTORIES_PATH.exists():
            return []
        try:
            with open(AGENT_TRAJECTORIES_PATH, "r", encoding="utf-8") as f:
                records = json.load(f)
            return list(reversed(records))[:limit]
        except Exception:
            return []


# =========================================================================
# CLI Runner for standalone testing
# =========================================================================

if __name__ == "__main__":
    test_question = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "What is the acoustic resonance frequency range for drone MEMS gyroscopes, and what is the difference between max and min in kHz?"
    )

    print(f"\n🚀 Running Agentic Assistant on question:\n'{test_question}'\n")
    agent = AgenticAssistant()
    
    if not agent.api_key:
        print("❌ Error: OPENAI_API_KEY must be configured in .env to run agent.")
        sys.exit(1)

    traj = agent.run(test_question)

    print("\n--- AGENT TRAJECTORY TRACE ---")
    for s in traj["steps"]:
        print(f"\n📍 Step {s['step']}:")
        if s.get("thought"):
            print(f"  💭 Thought: {s['thought']}")
        for tc in s["tool_calls"]:
            print(f"  🛠️ Tool Call: {tc['name']}({tc['arguments']})")
        for obs in s["observations"]:
            preview = obs['output'][:140] + "..." if len(obs['output']) > 140 else obs['output']
            print(f"  👁️ Observation: {preview}")

    print("\n" + "=" * 60)
    print("🎯 FINAL ANSWER:")
    print(traj["final_answer"])
    print("=" * 60)
    print(f"⚡ Latency: {traj['latency_sec']}s | 🪙 Cost: ${traj['cost_usd']:.5f} | 📊 Steps: {len(traj['steps'])}")
