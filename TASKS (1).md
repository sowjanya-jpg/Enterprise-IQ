# EnterpriseIQ – Development Tasks & Roadmap

**Project:** EnterpriseIQ – AI-Powered Enterprise Knowledge Assistant  
**Goal:** Build a production-style, interview-ready RAG system with high technical novelty (target 9/10)  
**Stack:** Python 3.11 · Ollama · LangChain · FAISS · BM25 · Cross-Encoder · Streamlit · FastAPI · PyMuPDF  
**Last updated:** 2026-11-10

---

## How to use this file

- Mark tasks as `[x]` when completed
- Keep notes under each phase
- This file is the single source of truth for development progress

---

## Phase 1 – Environment & Project Foundation
**Status:** Not started  
**Goal:** Clean, reproducible development environment and project skeleton

### Tasks
- [ ] Install Python 3.11 and add to PATH
- [ ] Install VS Code
- [ ] Install Ollama
- [ ] Pull models: `qwen2.5:3b` and `nomic-embed-text`
- [ ] Create project folder `EnterpriseIQ`
- [ ] Create and activate virtual environment
- [ ] Create full folder structure (backend, frontend, data, config, tests, scripts)
- [ ] Create `requirements.txt` with pinned versions
- [ ] Create basic `README.md`
- [ ] Create `.gitignore`
- [ ] Verify Ollama is working (`ollama run qwen2.5:3b`)

### Outcome
Working local environment + clean repository skeleton ready for development.

---

## Phase 2 – PDF Document Processing Engine
**Status:** Not started  
**Goal:** Reliable page-accurate text extraction from PDFs

### Tasks
- [ ] Implement `pdf_processor.py` using PyMuPDF
- [ ] Extract text page-by-page with correct page numbers
- [ ] Basic text cleaning (whitespace, repeated headers/footers)
- [ ] Attach metadata (filename, page number, document id)
- [ ] Handle multi-page documents cleanly
- [ ] Write unit tests for extraction
- [ ] Test with sample HR handbook / policy PDFs

### Outcome
Any uploaded PDF can be converted into clean, page-aware text ready for chunking.

---

## Phase 3 – Intelligent Chunking + Metadata Enrichment
**Status:** Not started  
**Goal:** High-quality chunks that preserve meaning and support precise citations

### Tasks
- [ ] Implement recursive character text splitter with overlap
- [ ] Attach rich metadata to every chunk (doc name, page, chunk_id)
- [ ] Support configurable chunk size and overlap
- [ ] Generate unique chunk IDs
- [ ] Write tests for chunking edge cases (very short docs, very long pages)

### Outcome
Documents are split into meaningful, citable chunks.

---

## Phase 4 – Embedding Generation + FAISS Vector Store
**Status:** Not started  
**Goal:** Semantic search foundation

### Tasks
- [ ] Implement embedding service (prefer Ollama `nomic-embed-text`)
- [ ] Create FAISS index (with metadata support)
- [ ] Support adding documents dynamically
- [ ] Support deleting documents and updating the index
- [ ] Persist FAISS index + metadata to disk
- [ ] Load existing index on startup

### Outcome
Fast semantic retrieval over all uploaded documents.

---

## Phase 5 – Hybrid Search (Dense + Sparse)
**Status:** Not started  
**Goal:** First major novelty upgrade

### Tasks
- [ ] Add BM25 index (rank_bm25)
- [ ] Implement hybrid retrieval (FAISS + BM25)
- [ ] Implement Reciprocal Rank Fusion (RRF)
- [ ] Make fusion weights configurable
- [ ] Test retrieval quality on technical and policy questions

### Outcome
Much better retrieval on both semantic queries and exact terminology.

---

## Phase 6 – Cross-Encoder Reranking
**Status:** Not started  
**Goal:** Second major quality jump

### Tasks
- [ ] Integrate cross-encoder model (`ms-marco-MiniLM-L-6-v2`)
- [ ] Rerank the hybrid search results
- [ ] Make top-n after reranking configurable
- [ ] Measure improvement in context quality

### Outcome
Higher precision of the context passed to the LLM.

---

## Phase 7 – Core RAG Pipeline + Hallucination Control
**Status:** Not started  
**Goal:** Reliable, grounded question answering

### Tasks
- [ ] Build full RAG pipeline (retrieve → rerank → prompt → generate)
- [ ] Design strong system prompt that forces grounding
- [ ] Implement explicit “I could not find sufficient information” behavior
- [ ] Add basic confidence / relevance filtering
- [ ] Support streaming responses (optional but recommended)

### Outcome
Answers that stay faithful to the uploaded documents.

---

## Phase 8 – Source Citations
**Status:** Not started  
**Goal:** Enterprise-grade transparency and verifiability

### Tasks
- [ ] Extract document name + page number from retrieved chunks
- [ ] Extract a relevant quote snippet for each citation
- [ ] Return structured citations with every answer
- [ ] Display citations cleanly in the UI

### Outcome
Every answer is verifiable by the user.

---

## Phase 9 – Conversation Memory + Multi-turn Context
**Status:** Not started  
**Goal:** Natural follow-up questions

### Tasks
- [ ] Implement conversation history (sliding window)
- [ ] Make memory document-aware
- [ ] Ensure follow-up questions resolve correctly
- [ ] Test multi-turn conversations thoroughly

### Outcome
The assistant understands context across turns.

---

## Phase 10 – Document Management + Multi-Document Intelligence
**Status:** Not started  
**Goal:** Real enterprise usability

### Tasks
- [ ] Support uploading multiple PDFs
- [ ] List currently loaded documents
- [ ] Delete documents and remove them from the index
- [ ] Re-index capability
- [ ] Basic multi-document reasoning
- [ ] Simple document comparison mode (“Compare leave policy in Handbook 2025 vs 2026”)

### Outcome
Users can work with many documents and ask cross-document questions.

---

## Phase 11 – FastAPI Backend + Streamlit Frontend
**Status:** Not started  
**Goal:** Clean full-stack application

### Tasks
- [ ] FastAPI endpoints: `/upload`, `/chat`, `/documents`, `/health`
- [ ] Proper request/response models (Pydantic)
- [ ] Error handling and validation
- [ ] Streamlit chat interface
- [ ] Document sidebar (upload, list, delete)
- [ ] Source citation display under answers
- [ ] Loading states and basic UX polish

### Outcome
Professional-looking, demo-ready application.

---

## Phase 12 – Dockerization, Polish & Interview Readiness
**Status:** Not started  
**Goal:** Deployable and defendable project

### Tasks
- [ ] Write Dockerfile
- [ ] Write docker-compose.yml
- [ ] Final cleanup of project structure
- [ ] Comprehensive README.md (architecture, how to run, design decisions)
- [ ] Basic evaluation script or notes (retrieval quality)
- [ ] Prepare talking points for technical interviews
- [ ] End-to-end smoke test

### Outcome
A project you can clone, run, and confidently explain in an interview.

---

## Novelty Checklist (Target 9/10)

- [ ] Hybrid search (FAISS + BM25 + RRF)
- [ ] Cross-encoder reranking
- [ ] Strong hallucination rejection
- [ ] Page-level + quote citations
- [ ] Multi-document reasoning
- [ ] Document comparison mode
- [ ] Conversation memory
- [ ] Clean FastAPI + Streamlit architecture
- [ ] Fully local (Ollama)
- [ ] Docker support

---

## Notes & Decisions Log

| Date       | Decision / Note                                      | Reason |
|------------|------------------------------------------------------|--------|
| 2026-11-10 | Start with Ollama + local models                     | Zero cost + offline demo |
| 2026-11-10 | Use hybrid search + reranker from early phases       | Maximize novelty early |
|            |                                                      |        |

---

**Current Focus:** Phase 1  

When a phase is fully completed, update its status to **Completed** and move to the next phase.
