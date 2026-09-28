# EPIC INC — UAS Cybersecurity RAG Assistant

A production-grade Retrieval-Augmented Generation (RAG) system built from scratch in Python for querying and researching *"Unmanned Aircraft Systems in the Cyber Domain: Protecting USA's Advanced Air Assets"* (2nd ed., 2019) by R.K. Nichols et al.

---

## 👥 Team Members

- **Manimeghalai**
- **Anbuselvan**
- **Madhavan**
- **Praveen Kumar**

---

## 🚀 Key Features

1. **From-Scratch RAG Architecture**:
   - Zero heavyweight RAG frameworks (no LangChain, no LlamaIndex).
   - Clean, modular Python 3.12 architecture.

2. **Hybrid Retrieval**:
   - **Dense Semantic Retrieval**: OpenAI `text-embedding-3-small` (1536 dim) with **FAISS `IndexFlatIP`** (Cosine Similarity via L2 normalization).
   - **Sparse Lexical Retrieval**: BM25 Okapi for exact acronym and terminology matching (e.g., *CAA*, *ADS-B*, *TCAS*, *MEMS*, *HR 302*).
   - **Rank Fusion**: Reciprocal Rank Fusion (RRF) combining dense and sparse rankings.

3. **Strict Context Grounding & Citations**:
   - Every factual response is strictly grounded in retrieved passages with source document and page number citations (e.g. `[9781944548155.pdf, p. 182]`).
   - Powered by OpenAI `gpt-4o-mini`.

4. **Robust Guardrails**:
   - **Out-of-Scope Handling**: Graceful refusals for questions outside the UAS cyber domain (*"I don't have information about this in the provided documents."*).
   - **Ambiguous Queries**: Contextual clarification guidance.

5. **Interactive Web Interface**:
   - Built with **Gradio 6**, featuring:
     - 💬 **Interactive Research Chatbot** with expandable passage citations and live cost/latency badges.
     - 🔍 **Retrieval Inspector Sandbox** for exploring Top-K chunks, Cosine similarity, and BM25 scores.
     - 📊 **Evaluation Benchmark Runner** to execute the 45-question test suite on demand.
     - ⚙️ **Corpus & Index Manager** for one-click indexing and dataset stats.

---

## 📂 Repository Structure

```
Epic-Inc/
├── README.md                      # Project documentation and guide
├── .gitignore                     # Git ignore file (.venv, .env, data/)
├── 2_corpus_preparation.md        # Assignment 0 specification
├── 3_evaluation_questions.md      # Assignment 1 specification
├── 5_rag_project.md               # RAG project guidelines and rules
├── data/                          # Shared data directory (gitignored)
│   ├── sources/
│   │   └── 9781944548155.pdf     # Primary source PDF (667 pages)
│   ├── corpus.json                # Extracted clean text page-by-page
│   ├── sample.json                # First 10 entries for verification
│   ├── chunks.json                # Overlapping text chunks with metadata
│   ├── index.faiss                # FAISS vector index
│   └── questions.json             # 45 benchmark evaluation questions
├── scripts/
│   ├── extract.py                 # PDF text extraction & cleaning script
│   └── EXTRACTION_REPORT.md       # Corpus extraction findings and stats
└── app/
    ├── __init__.py                # Package initializer
    ├── config.py                  # Global settings, paths, pricing constants
    ├── chunker.py                 # Overlapping text chunker module
    ├── vector_store.py            # OpenAI embeddings & FAISS vector store
    ├── retriever.py               # Hybrid retriever (FAISS + BM25 + RRF)
    ├── rag_engine.py              # Prompt construction, LLM generation, costs
    ├── evaluate.py                # Automated evaluation benchmark script
    └── main.py                    # Gradio web application UI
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
uv pip install openai faiss-cpu gradio tiktoken python-dotenv rank-bm25 numpy pymupdf pdfplumber beautifulsoup4
```

### 3. Configure API Key
Create a `.env` file in the project root:
```env
OPENAI_API_KEY=sk-your-openai-api-key-here
```
*(Alternatively, enter your API key directly in the Web UI).*

---

## 🏃 How to Run

### Step 1: Extract Corpus (Assignment 0)
```bash
python scripts/extract.py
```

### Step 2: Create Chunks & Build FAISS Index
```bash
python app/chunker.py
# The FAISS index is automatically created on first run or via the Web UI
```

### Step 3: Launch Web Application
```bash
python app/main.py
```
Open your browser and navigate to: **`http://localhost:7860`**

### Step 4: Run Evaluation Benchmark (Assignment 1)
```bash
python app/evaluate.py
```

---

## 📊 Corpus & Evaluation Statistics

- **Source Document**: `9781944548155.pdf` (*Unmanned Aircraft Systems in the Cyber Domain*, 2nd ed., 2019)
- **Total Corpus Pages**: 667
- **Total Text Characters**: 1,180,375
- **Total Chunks Generated**: 1,373 chunks (~922 chars/chunk)
- **Evaluation Questions**: 45 questions across 5 categories:
  - 12 Factual
  - 10 Cross-Reference (covering 4 sub-types)
  - 14 Retrieval Stress-Tests (covering 10 sub-types)
  - 5 Out-of-Scope (for testing graceful refusal)
  - 4 Ambiguous (for testing clarification)
  - Exactly 5 marked `"priority": true`

---

## 💰 Budget & Cost Optimization
- **Embed Once, Save to Disk**: All 1,373 chunks are embedded once using `text-embedding-3-small` (~315k tokens ≈ **$0.006 total embedding cost**).
- **Inference Cost**: Each user question costs ~**$0.00015** using `gpt-4o-mini`.
- Entire evaluation run costs **< $0.05**, comfortably below the $5.00 limit.
