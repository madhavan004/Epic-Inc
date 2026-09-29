# EPIC INC — UAS Cybersecurity RAG Assistant

A next-generation Retrieval-Augmented Generation (RAG) platform built from scratch in Python for querying and researching *"Unmanned Aircraft Systems in the Cyber Domain: Protecting USA's Advanced Air Assets"* (2nd ed., 2019) by R.K. Nichols et al.

---

## 👥 Team Members

- **Manimeghalai**
- **Anbuselvan**
- **Madhavan**
- **Praveen Kumar**

---

## 🚀 Advanced Features & Extensions (from `8_extensions.md`)

1. **Multi-Turn Conversation Memory & Past Chat Sessions**:
   - **Conversation History:** Maintains multi-turn context for natural follow-up questions (*"What did you mention about the first author?"*).
   - **Contextual Query Reformulation:** Automatically resolves conversational pronouns into standalone search queries.
   - **Session Management:** Save, load, and switch between past conversation sessions stored in `data/sessions/`.
   - **Export Transcripts:** Download any conversation transcript with citations in clean Markdown format.

2. **Hybrid Retrieval (Dense FAISS + Sparse BM25)**:
   - **Dense Semantic Retrieval**: OpenAI `text-embedding-3-small` (1536 dim) with **FAISS `IndexFlatIP`** (Cosine Similarity via L2 normalization).
   - **Sparse Lexical Retrieval**: BM25 Okapi for exact acronym and terminology matching (e.g., *CAA*, *ADS-B*, *TCAS*, *MEMS*, *HR 302*).
   - **Reciprocal Rank Fusion (RRF)**: Merges dense and sparse rankings without arbitrary score scaling.

3. **Query Expansion (Multi-Query Generation)**:
   - Optional toggle generating 2-3 query variants to maximize retrieval recall on complex topics.

4. **Dynamic Prompt Personas**:
   - **Standard Grounded Assistant**: Balanced, thorough answers with exact citations.
   - **Executive Defense Briefing**: High-level bulleted summary for leadership.
   - **Technical Deep Dive**: In-depth equations, hardware protocols, and aerodynamic effects.
   - **Strict Factual QA**: Minimal prose, direct answers only.

5. **Side-by-Side Comparison Sandbox**:
   - Live interactive testing comparing **Dense FAISS vs Sparse BM25 vs Hybrid RRF** side-by-side with latency and similarity scores.

6. **1,373 Chunk Browser**:
   - Search, inspect, and verify every chunk across all 667 pages of the textbook by keyword or page range.

7. **Real-Time Analytics & $5 Budget Guardrail**:
   - Live cost calculator tracking prompt/completion tokens and USD spend per query and per session against the **$5.00 limit**.
   - Logs events to `data/cost_log.json`.

8. **User Feedback Collection**:
   - Built-in 👍 Helpful / 👎 Not Helpful buttons logging ratings and queries to `data/feedback_log.json`.

9. **Strict Grounding & Out-of-Scope Guardrails**:
   - Precise document + page citations (e.g. `[9781944548155.pdf, p. 182]`).
   - Rejects non-corpus questions (*"I don't have information about this in the provided documents."*).

---

## 📂 Repository Structure

```
Epic-Inc/
├── README.md                      # Complete system documentation
├── .gitignore                     # Ignores .venv, .env, and data/
├── .env.example                   # Environment configuration template
├── 8_extensions.md                # Hackathon extensions & ideas reference
├── data/                          # Shared data directory (gitignored)
│   ├── sources/
│   │   └── 9781944548155.pdf     # Primary source PDF (667 pages)
│   ├── corpus.json                # Extracted text page-by-page
│   ├── sample.json                # First 10 pages for verification
│   ├── chunks.json                # 1,373 overlapping text chunks
│   ├── index.faiss                # FAISS vector index
│   ├── questions.json             # 45 benchmark evaluation questions
│   ├── eval_results.json          # Benchmark evaluation outputs
│   ├── cost_log.json              # Granular API cost log
│   ├── feedback_log.json          # User feedback ratings
│   └── sessions/                  # Persistent chat session JSON files
├── scripts/
│   ├── extract.py                 # PDF extraction & cleaning script
│   ├── EXTRACTION_REPORT.md       # Corpus extraction findings and stats
│   ├── retrieval_checker.py       # Single-question retrieval inspector (Assignment 2)
│   ├── eval_runner.py             # 45-question automated evaluation runner (Assignment 2)
│   └── FAILURE_LOG.md             # Documented failures, fixes & regression log (Assignment 2)
└── app/
    ├── __init__.py                # App package initializer
    ├── config.py                  # Global settings, paths, pricing constants
    ├── chunker.py                 # Overlapping text chunker module
    ├── vector_store.py            # OpenAI embeddings & FAISS vector store
    ├── retriever.py               # Hybrid retriever (FAISS + BM25 + RRF)
    ├── rag_engine.py              # Conversation memory, query expansion, citations
    ├── evaluate.py                # Automated evaluation benchmark script
    └── main.py                    # Multi-tab Gradio 6.0 Web Application
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
- Python 3.12+
- `uv` (recommended) or standard `pip`
- OpenAI API Key

### 2. Environment Setup
```bash
# Clone the repository
git clone https://github.com/madhavan004/Epic-Inc.git
cd Epic-Inc

# Create and activate virtual environment with uv
uv venv --python 3.12
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install required dependencies
uv pip install openai faiss-cpu gradio tiktoken python-dotenv rank-bm25 numpy pandas pymupdf pdfplumber beautifulsoup4
```

### 3. Configure API Key
Create a `.env` file in the project root:
```env
OPENAI_API_KEY=sk-your-openai-api-key-here
```

---

## 🏃 How to Run

### 1. Launch the Web Application
```bash
.venv\Scripts\python.exe app/main.py
```
Open your browser at: **`http://localhost:7860`**

### 2. Run the Evaluation Benchmark (CLI)
```bash
.venv\Scripts\python.exe app/evaluate.py
```

---

## 📊 Benchmark Statistics

- **Corpus**: 667 pages, 1,180,375 characters
- **Chunks**: 1,373 chunks (~922 chars/chunk)
- **Evaluation Suite**: 45 questions across 5 categories
- **Retrieval Hit Rate**: **80.0%**
- **Out-of-Scope Refusal Accuracy**: **100.0%**
- **Average Query Cost**: **$0.0002**
