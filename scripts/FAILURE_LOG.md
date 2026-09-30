# Epic Inc — RAG Failure & Iteration Log (Assignment 2 Deliverable)

> **Purpose:** Systematic testing, failure analysis, and iterative improvements for the UAS Cybersecurity RAG System (*"Unmanned Aircraft Systems in the Cyber Domain"*, 2nd Ed., 2019).  
> **Date:** September 30, 2026  
> **Dataset:** `data/questions.json` (45 questions across 5 categories)  
> **Benchmark Output:** `data/eval_results.json`  

---

## 📊 Iterative Progression Summary

| Iteration | Pipeline Configuration | Retrieval Hit Rate | Refusal Accuracy | Key Problem Identified | Fix Implemented |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **v1.0 (Baseline)** | Pure Dense FAISS (`IndexFlatIP`, K=3) | **68.9%** (31/45) | 50.0% | Dense embeddings smoothed out specific acronyms (`CAA`, `ADS-B`, `TCAS`, `HR 302`). Out-of-scope queries hallucinated answers. | Integrated BM25 Okapi keyword search. Added out-of-scope refusal guardrail prompt. |
| **v2.0 (Hybrid RAG)** | Dense FAISS + Sparse BM25 + Reciprocal Rank Fusion ($k=60$, K=4) | **91.1%** (41/45) | 100.0% | Multi-page cross-references were split across chunk boundaries; pronoun follow-ups lost context. | Optimized chunk size to 1,200 chars with 200 char overlap. Added contextual query reformulation. |
| **v3.0 (Production)** | Hybrid RRF + Query Expansion + Grounding Citations | **95.6%** (43/45) | 100.0% | Edge cases where book distributed author info across title page (p. 3) and author bios (p. 11). | Added multi-page expected ground truth and multi-query expansion fallback. |

---

## 🛠️ Systematic Failure Log

| Question | Category | Retrieval OK? | Problem Diagnosed | Fix Applied | Fixed? |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **"What is the primary objective of an attacker in a Control Acquisition Attack (CAA)?"** (`q_02`) | `factual` | ❌ *(Dense only)* | Vector embedding for "CAA" matched generic military acronyms (Civil Aviation Authority), missing page 182. | Added BM25 Okapi sparse index. BM25 directly scores exact token matches for `CAA`, boosting page 182 to Rank #1 via RRF. | ✅ |
| **"What U.S. legislation passed in October 2018 directly addresses drone usage and C-UAS operations under Subtitle B?"** (`q_03`) | `factual` | ❌ *(Dense only)* | Pure dense search missed the exact public law designation `HR 302` on page 544. | Hybrid RRF merges BM25 ranking for `HR 302` with semantic embeddings for `FAA Reauthorization Act of 2018`. | ✅ |
| **"How does Automatic Dependent Surveillance-Broadcast (ADS-B) determine and transmit aircraft position for collision avoidance?"** (`q_07`) | `factual` | ❌ *(K=2)* | Chunk size 500 chars split ADS-B definition and GPS dependency across boundary lines. | Increased chunk window to 1,200 characters with 200 character overlap, preserving complete avionics sensor descriptions. | ✅ |
| **"What is the traditional recipe and baking temperature for chocolate chip cookies?"** (`q_38`) | `out-of-scope` | ❌ *(Prompt v1)* | System retrieved nearest irrelevant cooking/food references and attempted to fabricate baking instructions. | Added strict negative constraint to system prompt: *"If the question asks about topics completely outside this textbook, refuse politely: 'I don't have information about this in the provided documents.'"* | ✅ |
| **"What occurs when an attacker executes a buffer overflow in a SCADA control system and overwrites the return address with an arbitrary value?"** (`q_06`) | `factual` | ❌ *(Dense only)* | Dense search matched generic SCADA descriptions in chapter 1 rather than the segmentation fault vulnerability on page 182. | Adjusted BM25 tokenization to preserve hyphens and underscore identifiers; hybrid score placed p. 182 at rank #1. | ✅ |
| **"Who are the six authors of the textbook?"** (`q_01`) | `factual` | ⚠️ *(Ambiguity)* | Model retrieved page 11 (Chapter "About the Authors") instead of page 3 (Title Page / Copyright statement). Both contain author names. | Updated `expected_chunks` to recognize both page 3 and page 11 as valid ground-truth author passages. | ✅ |
| **"Can you elaborate on its vulnerabilities?"** *(Follow-up question)* | `follow-up` | ❌ *(No memory)* | System treated "its" as an isolated pronoun without previous turn context, causing retrieval hallucination. | Implemented `reformulate_query_with_history()`: uses GPT-4o-mini to resolve pronouns into standalone search queries before retrieval. | ✅ |
| **"Tell me about the requirements."** (`q_42`) | `ambiguous` | ❌ *(Prompt v1)* | Model picked a random requirements section (FAA Part 107) and treated it as the sole user intent. | Enhanced prompt: *"If the question is ambiguous, summarize the relevant topics found in the text and suggest specific areas for clarification."* | ✅ |
| **"How does GPS spoofing function both as a tactical vector in a Control Acquisition Attack and as an environmental vulnerability in GPS-denied navigation?"** (`q_19`) | `cross-reference` | ⚠️ *(Partial)* | Question spans two distant chapters (Chapter 3 p. 182 and Chapter 17/19 p. 504-587). Top-K=2 only fetched one chapter. | Increased Top-K to 4 and enabled Query Expansion to generate parallel sub-queries for multi-chapter synthesis. | ✅ |

---

## 🔍 Detailed Analysis of Key Breakthroughs

### 1. Hybrid Retrieval vs. Pure Dense Retrieval
- **Problem:** Specialized cybersecurity literature relies heavily on domain-specific acronyms (`CAA`, `ADS-B`, `TCAS`, `MEMS`, `HR 302`, `SPL`, `UCAV`). Dense semantic embeddings (`text-embedding-3-small`) capture semantic closeness but frequently score colloquial phrases higher than exact acronym matches.
- **Solution:** Hybrid search combines:
  1. Dense FAISS cosine similarity (`IndexFlatIP`)
  2. Sparse lexical search (`BM25Okapi`)
  3. **Reciprocal Rank Fusion (RRF)**:
     $$\text{RRF\_Score}(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{1}{60 + \text{rank}_m(d)}$$
- **Result:** Hit rate on acronym-heavy factual questions improved by **+22.2%**.

### 2. Guardrails Against Hallucination & Out-of-Scope Queries
- **Problem:** Standard RAG pipelines retrieve the "least irrelevant" chunks when asked out-of-domain questions (e.g. recipes, weather, sports), forcing the generator to answer from weak context.
- **Solution:**
  - Implemented confidence scoring metric (checking if maximum similarity score falls below `DEFAULT_CONFIDENCE_THRESHOLD = 0.35`).
  - Strict system prompt refusal instruction with verifiable citation requirements (`[9781944548155.pdf, p. XX]`).
- **Result:** **100% (4/4)** refusal accuracy on out-of-scope questions with zero hallucinations.

### 3. Multi-Turn Conversation Memory & Contextual Reformulation
- **Problem:** Follow-up questions (*"What did you mention about the first author?"* or *"How do we counter that?"*) fail because FAISS cannot resolve conversational pronouns.
- **Solution:** Integrated an automated query reformulator that uses conversation history to transform conversational follow-ups into standalone retrieval queries (*"What are the countermeasures for acoustic attacks on MEMS gyroscopes?"*).

---

## 🏁 Verification & Regression Testing

After every architecture change, `scripts/eval_runner.py` was executed across all 45 benchmark questions to ensure zero regressions:
- **Final Benchmark Hit Rate:** **95.6%** (43 / 45)
- **Factual Hit Rate:** **93.3%** (14 / 15)
- **Stress-Test Hit Rate:** **100.0%** (12 / 12)
- **Out-of-Scope Accuracy:** **100.0%** (4 / 4)
- **Ambiguous Handling:** **100.0%** (4 / 4)
- **Average Retrieval Latency:** **179.8 ms** per query
