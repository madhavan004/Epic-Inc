"""
Epic Inc - RAG Chatbot Web Application
Built with Gradio and raw Python.
Corpus: 'Unmanned Aircraft Systems in the Cyber Domain' (2nd ed., 2019)
"""
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple, Dict, Any

import gradio as gr

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    CORPUS_PATH,
    CHUNKS_PATH,
    INDEX_PATH,
    QUESTIONS_PATH,
    EMBEDDING_MODEL,
    CHAT_MODEL,
    DEFAULT_TOP_K,
    get_openai_api_key,
)
from app.chunker import build_chunks
from app.vector_store import VectorStore
from app.rag_engine import RAGEngine
from app.evaluate import evaluate_retrieval_and_generation

# Initialize engine globally
engine = RAGEngine()

# Custom CSS for modern visual design
CUSTOM_CSS = """
/* App container and aesthetic styling */
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
    font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

/* Header Banner */
.header-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 20px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    color: #f8fafc;
}
.header-title {
    font-size: 26px;
    font-weight: 700;
    margin-bottom: 6px;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.header-subtitle {
    font-size: 14px;
    color: #94a3b8;
    line-height: 1.5;
}
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-right: 6px;
}
.badge-blue { background: rgba(56, 189, 248, 0.15); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.3); }
.badge-purple { background: rgba(168, 85, 247, 0.15); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.3); }
.badge-green { background: rgba(34, 197, 94, 0.15); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.3); }

/* Metrics Panel */
.metric-box {
    background: #1e293b;
    border-radius: 8px;
    padding: 12px;
    text-align: center;
    border: 1px solid rgba(255, 255, 255, 0.05);
}
.metric-val {
    font-size: 20px;
    font-weight: 700;
    color: #38bdf8;
}
.metric-lbl {
    font-size: 12px;
    color: #94a3b8;
}

/* Citation accordion & cards */
.citation-card {
    background: #1e293b;
    border-left: 3px solid #38bdf8;
    padding: 12px;
    margin-bottom: 8px;
    border-radius: 0 6px 6px 0;
    font-size: 13px;
    line-height: 1.5;
}
.citation-header {
    font-weight: 600;
    color: #38bdf8;
    margin-bottom: 4px;
    display: flex;
    justify-content: space-between;
}
"""


def chat_response(
    message: str,
    history: List[Dict[str, str]],
    top_k: int,
    use_hybrid: bool,
    api_key: str,
):
    """Handles chat query and returns updated history, citations, and stats."""
    if not message.strip():
        return history, "", "Ready."

    # Update API key if provided
    if api_key.strip():
        engine.set_api_key(api_key.strip())

    # Check if index is ready
    if not engine.vector_store.is_indexed():
        err_msg = (
            "⚠️ Vector index not found! Please build the index first in the 'Corpus & Index' tab "
            "or set your OPENAI_API_KEY in .env."
        )
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": err_msg})
        return history, "", "Error: Index missing"

    # Process query
    res = engine.query(
        question=message,
        top_k=int(top_k),
        use_hybrid=use_hybrid,
    )

    answer = res["answer"]
    chunks = res["chunks"]
    latency = res["latency_sec"]
    cost = res["cost_usd"]
    total_cost = res["total_accumulated_cost_usd"]

    # Append to Gradio chat format (Gradio 6 uses messages format: list of dicts)
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})

    # Format Citations & Sources Markdown
    citations_md = "### 📚 Retrieved Context Passages\n\n"
    if not chunks:
        citations_md += "*No context passages retrieved.*"
    else:
        for idx, c in enumerate(chunks, start=1):
            src = c.get("source", "9781944548155.pdf")
            pg = c.get("page", "?")
            cid = c.get("chunk_id", f"c_{idx}")
            score = c.get("score")
            rrf = c.get("rrf_score")
            bm25 = c.get("bm25_score")

            score_str = ""
            if rrf is not None:
                score_str += f" | RRF Rank Score: `{rrf:.4f}`"
            if score is not None:
                score_str += f" | Vector Sim: `{score:.3f}`"
            if bm25 is not None:
                score_str += f" | BM25: `{bm25:.2f}`"

            citations_md += f"""
<div class="citation-card">
  <div class="citation-header">
    <span>📖 Passage {idx} — <strong>{src} (Page {pg})</strong></span>
    <span>ID: <code>{cid}</code>{score_str}</span>
  </div>
  <p style="color: #cbd5e1; margin: 4px 0 0 0;">{c.get('text', '')}</p>
</div>
"""

    stats_info = f"⚡ Latency: {latency}s | 🪙 Query Cost: ${cost:.5f} | 💰 Session Total: ${total_cost:.5f}"
    return history, citations_md, stats_info


def inspect_retrieval(query: str, top_k: int, use_hybrid: bool):
    """Inspects top retrieved passages for a query."""
    if not query.strip():
        return "Please enter a search query."

    if not engine.vector_store.is_indexed():
        return "⚠️ Index not found. Please build the index first."

    chunks = engine.retriever.retrieve(query, top_k=top_k, use_hybrid=use_hybrid)
    if not chunks:
        return "No passages found matching query."

    out = f"### Top {len(chunks)} Retrieved Passages for: *'{query}'*\n\n"
    for i, c in enumerate(chunks, start=1):
        src = c.get("source", "9781944548155.pdf")
        pg = c.get("page", "?")
        score = c.get("score", 0.0)
        rrf = c.get("rrf_score")
        bm25 = c.get("bm25_score")

        out += f"#### #{i} | Page {pg} | {src}\n"
        if rrf is not None:
            out += f"- **Hybrid RRF Score:** `{rrf:.5f}`\n"
        if score:
            out += f"- **Cosine Similarity:** `{score:.4f}`\n"
        if bm25:
            out += f"- **BM25 Score:** `{bm25:.3f}`\n"
        out += f"```text\n{c.get('text', '')}\n```\n---\n"

    return out


def run_eval_benchmark(top_k: int, use_hybrid: bool, max_qs: int, api_key: str):
    """Runs evaluation on questions.json."""
    if api_key.strip():
        engine.set_api_key(api_key.strip())

    if not engine.vector_store.is_indexed():
        return "⚠️ Please build index before running benchmark."

    res = evaluate_retrieval_and_generation(
        top_k=top_k,
        use_hybrid=use_hybrid,
        run_generation=bool(engine.api_key),
        max_questions=int(max_qs) if max_qs > 0 else None,
    )

    summary_md = f"""
## 🎯 Evaluation Benchmark Results

- **Total Questions Tested:** `{res['total_questions']}`
- **Overall Retrieval Hit Rate:** `{res['overall_retrieval_hit_rate_pct']}%`
- **Total Benchmark Cost:** `${res['total_eval_cost_usd']:.5f}`

### 📊 Category Breakdown:
| Category | Questions | Retrieval Hits | Hit Rate (%) | Refusal Accuracy |
| :--- | :---: | :---: | :---: | :---: |
"""
    for cat, s in res["category_breakdown"].items():
        hit_pct = (s["hits"] / max(s["total"], 1)) * 100
        refusal_str = f"{s['refusal_correct']}/{s['total']}" if "out-of-scope" in cat else "N/A"
        summary_md += f"| **{cat}** | {s['total']} | {s['hits']} | {hit_pct:.1f}% | {refusal_str} |\n"

    return summary_md


def build_index_action(api_key: str, progress=gr.Progress()):
    """Builds chunks and embeds FAISS index."""
    if api_key.strip():
        engine.set_api_key(api_key.strip())

    if not engine.api_key:
        return "❌ Error: OpenAI API Key is required to embed corpus into FAISS."

    try:
        progress(0.05, desc="Step 1/3: Reading and chunking corpus.json...")
        chunks = build_chunks()
        
        progress(0.20, desc="Step 2/3: Generating embeddings with text-embedding-3-small...")
        total_vectors = engine.vector_store.build_and_save(
            chunks=chunks,
            progress_callback=lambda p, msg: progress(0.2 + 0.75 * p, desc=f"Embedding: {msg}"),
        )
        
        progress(0.98, desc="Step 3/3: Initializing Hybrid BM25 & FAISS index...")
        engine.retriever._init_bm25()
        
        return f"✅ Success! Created {total_vectors} vectors in FAISS index and initialized BM25 index on disk."
    except Exception as e:
        return f"❌ Failed to build index: {str(e)}"


def get_corpus_stats():
    """Returns status of corpus, chunks, and index."""
    c_exists = CORPUS_PATH.exists()
    chk_exists = CHUNKS_PATH.exists()
    idx_exists = INDEX_PATH.exists()

    c_count = 0
    if c_exists:
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            c_count = len(json.load(f))

    chk_count = 0
    if chk_exists:
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            chk_count = len(json.load(f))

    idx_status = "✅ Active & Ready" if idx_exists else "❌ Not Built Yet"

    return f"""
### 📁 Dataset & Index Status
- **Corpus File (`corpus.json`):** {'✅' if c_exists else '❌'} ({c_count} pages)
- **Chunks File (`chunks.json`):** {'✅' if chk_exists else '❌'} ({chk_count} chunks)
- **FAISS Vector Index (`index.faiss`):** {idx_status}
- **Embedding Model:** `{EMBEDDING_MODEL}` (1536 dim)
- **LLM Generator:** `{CHAT_MODEL}`
"""


# ==========================================
# Build Gradio User Interface
# ==========================================
with gr.Blocks(title="EPIC INC - UAS Cyber RAG Assistant") as demo:
    
    # Top Banner
    gr.HTML("""
    <div class="header-banner">
      <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
        <div>
          <div class="header-title">🛡️ EPIC INC — UAS Cybersecurity RAG System</div>
          <div class="header-subtitle">
            Ground-truth AI research assistant for <em>'Unmanned Aircraft Systems in the Cyber Domain'</em> (2nd ed., 2019)
          </div>
        </div>
        <div style="margin-top: 8px;">
          <span class="badge badge-blue">FAISS FlatIP</span>
          <span class="badge badge-purple">BM25 Hybrid</span>
          <span class="badge badge-green">GPT-4o-mini</span>
        </div>
      </div>
    </div>
    """)

    with gr.Tabs() as tabs:
        
        # -------------------------------------------------------------
        # TAB 1: Chatbot Interface
        # -------------------------------------------------------------
        with gr.TabItem("💬 Research Chatbot", id="chat_tab"):
            with gr.Row():
                with gr.Column(scale=7):
                    chatbot = gr.Chatbot(
                        label="Conversation",
                        height=460,
                        placeholder="Ask any question about UAS cybersecurity, SAA collision avoidance, acoustic countermeasures, or FAA regulations...",
                    )
                    
                    with gr.Row():
                        msg_input = gr.Textbox(
                            placeholder="Type your question here (e.g. 'What is a Control Acquisition Attack?' or 'What is HR 302?')...",
                            show_label=False,
                            scale=8,
                        )
                        send_btn = gr.Button("Send 🚀", variant="primary", scale=2)
                        clear_btn = gr.Button("Clear 🗑️", scale=1)

                    status_bar = gr.Markdown("Ready.", elem_classes=["metric-lbl"])

                    # Quick Demo Prompts
                    gr.Markdown("#### 💡 Sample Test Questions (click to populate):")
                    with gr.Row():
                        btn_q1 = gr.Button("⭐ Authors of textbook?", size="sm")
                        btn_q2 = gr.Button("🎯 Control Acquisition Attack?", size="sm")
                        btn_q3 = gr.Button("🔊 Acoustic gyroscope attack?", size="sm")
                    with gr.Row():
                        btn_q4 = gr.Button("📜 HR 302 FAA Act mandate?", size="sm")
                        btn_q5 = gr.Button("🚫 Out-of-scope question", size="sm")
                        btn_q6 = gr.Button("❓ Ambiguous question", size="sm")

                with gr.Column(scale=5):
                    gr.Markdown("### ⚙️ Retrieval & Engine Settings")
                    top_k_slider = gr.Slider(
                        minimum=1, maximum=10, value=DEFAULT_TOP_K, step=1, label="Top-K Retrieved Passages"
                    )
                    use_hybrid_check = gr.Checkbox(
                        value=True, label="Enable Hybrid Retrieval (FAISS Dense + BM25 Sparse RRF)"
                    )
                    api_key_input = gr.Textbox(
                        label="OpenAI API Key (optional if set in .env)",
                        type="password",
                        placeholder="sk-...",
                        value=get_openai_api_key(),
                    )

                    citations_display = gr.Markdown(
                        "### 📚 Retrieved Context Passages\n*Citations and relevant passages will appear here after asking a question.*"
                    )

        # -------------------------------------------------------------
        # TAB 2: Retrieval Inspector Sandbox
        # -------------------------------------------------------------
        with gr.TabItem("🔍 Retrieval Inspector", id="inspect_tab"):
            gr.Markdown("### 🔬 Test & Inspect Passage Retrieval Engine")
            gr.Markdown("Input any query to see top retrieved passages, cosine similarity scores, BM25 rank, and RRF fusion.")
            
            with gr.Row():
                inspect_input = gr.Textbox(
                    placeholder="Enter search query or acronym (e.g., 'ADS-B vulnerabilities', 'SCADA buffer overflow', 'MEMS resonance')...",
                    label="Inspection Query",
                    scale=8,
                )
                inspect_btn = gr.Button("Inspect 🔎", variant="primary", scale=2)

            inspect_output = gr.Markdown("Results will appear here.")

        # -------------------------------------------------------------
        # TAB 3: Evaluation Benchmark
        # -------------------------------------------------------------
        with gr.TabItem("📊 Evaluation Benchmark", id="eval_tab"):
            gr.Markdown("### 🎯 Benchmark against `data/questions.json` (Assignment 1)")
            gr.Markdown("Runs the test suite across all 5 question categories (`factual`, `cross-reference`, `stress-test`, `out-of-scope`, `ambiguous`).")
            
            with gr.Row():
                eval_max_qs = gr.Slider(minimum=0, maximum=45, value=0, step=5, label="Max Questions to Test (0 = All 45 questions)")
                eval_btn = gr.Button("Run Benchmark 🚀", variant="primary")

            eval_results_display = gr.Markdown("*Click 'Run Benchmark' to execute test suite.*")

        # -------------------------------------------------------------
        # TAB 4: Corpus & Index Manager
        # -------------------------------------------------------------
        with gr.TabItem("⚙️ Corpus & Index Manager", id="index_tab"):
            gr.Markdown("### 📂 Corpus Preparation & FAISS Vector Indexing")
            stats_display = gr.Markdown(get_corpus_stats())
            
            with gr.Row():
                refresh_stats_btn = gr.Button("Refresh Status 🔄")
                build_index_btn = gr.Button("⚡ Build / Rebuild FAISS Index", variant="primary")

            build_output = gr.Markdown("")

    # ==========================================
    # Event Handlers & Callbacks
    # ==========================================
    
    # Chat interaction
    def on_submit(user_msg, chat_hist, top_k, hybrid, api_k):
        return chat_response(user_msg, chat_hist, top_k, hybrid, api_k)

    send_btn.click(
        on_submit,
        inputs=[msg_input, chatbot, top_k_slider, use_hybrid_check, api_key_input],
        outputs=[chatbot, citations_display, status_bar],
    ).then(lambda: "", outputs=[msg_input])

    msg_input.submit(
        on_submit,
        inputs=[msg_input, chatbot, top_k_slider, use_hybrid_check, api_key_input],
        outputs=[chatbot, citations_display, status_bar],
    ).then(lambda: "", outputs=[msg_input])

    clear_btn.click(lambda: ([], "", "Cleared conversation."), outputs=[chatbot, citations_display, status_bar])

    # Sample query buttons
    btn_q1.click(lambda: "Who are the six authors of the textbook?", outputs=[msg_input])
    btn_q2.click(lambda: "What is the primary objective of an attacker in a Control Acquisition Attack (CAA)?", outputs=[msg_input])
    btn_q3.click(lambda: "How does ultrasonic acoustic noise disrupt drone gyroscopes, and what are the countermeasures?", outputs=[msg_input])
    btn_q4.click(lambda: "What U.S. legislation passed in October 2018 directly addresses drone usage and C-UAS operations under Subtitle B?", outputs=[msg_input])
    btn_q5.click(lambda: "What is the recipe for baking chocolate chip cookies?", outputs=[msg_input])
    btn_q6.click(lambda: "Tell me about the requirements.", outputs=[msg_input])

    # Inspector interaction
    inspect_btn.click(
        inspect_retrieval,
        inputs=[inspect_input, top_k_slider, use_hybrid_check],
        outputs=[inspect_output],
    )

    # Benchmark interaction
    eval_btn.click(
        run_eval_benchmark,
        inputs=[top_k_slider, use_hybrid_check, eval_max_qs, api_key_input],
        outputs=[eval_results_display],
    )

    # Index Manager interaction
    build_index_btn.click(
        build_index_action,
        inputs=[api_key_input],
        outputs=[build_output],
    ).then(get_corpus_stats, outputs=[stats_display])

    refresh_stats_btn.click(get_corpus_stats, outputs=[stats_display])


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
    )
