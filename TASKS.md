# EnterpriseIQ – Development Tasks & Roadmap

**Project:** EnterpriseIQ – AI-Powered Enterprise Knowledge Assistant  
**Goal:** Build a production-style, interview-ready RAG system with high technical novelty (target 9/10)  
**Stack:** Python 3.11/3.12 · Ollama · LangChain · FAISS · BM25 · Cross-Encoder · Streamlit · FastAPI · PyMuPDF  
**Last updated:** 2026-11-11

---

## How to use this file

- Mark tasks as `[x]` when completed
- Keep notes under each phase
- This file is the single source of truth for development progress

---

## Phase 1 – Environment & Project Foundation
**Status:** Completed  
**Goal:** Clean, reproducible development environment and project skeleton

### Tasks
- [x] Install Python 3.11/3.12 and add to PATH
- [x] Verify Python environment and dependencies
- [x] Install Ollama and setup service
- [x] Pull models: `qwen2.5:3b` and `nomic-embed-text`
- [x] Create project folder `EnterpriseIQ`
- [x] Verify virtual environment and package isolation
- [x] Create full folder structure (`backend/`, `frontend/`, `data/`, `config/`, `tests/`, `scripts/`, `notebooks/`)
- [x] Create `requirements.txt` with pinned versions
- [x] Create comprehensive `README.md`
- [x] Create `.gitignore` and `.env.example`
- [x] Verify Ollama and local model fallback architecture

### Outcome
Working local environment + clean repository skeleton ready for development.

---

## Phase 2 – PDF Document Processing Engine
**Status:** Completed  
**Goal:** Reliable page-accurate text extraction from PDFs

### Tasks
- [x] Implement `pdf_processor.py` using PyMuPDF (`fitz`)
- [x] Extract text page-by-page with correct 1-based page numbers
- [x] Text cleaning (whitespace normalization, newline cleaning, form-feed removal)
- [x] Attach metadata (filename, page number, document id, char count)
- [x] Handle multi-page documents cleanly
- [x] Detect scanned and near-empty PDFs with clear error handling (`PDFExtractionError`)
- [x] Write unit tests for extraction in `tests/test_pdf_processor.py` (5/5 tests passing)
- [x] Test with sample PDFs and edge cases

### Outcome
Any uploaded PDF can be converted into clean, page-aware text ready for chunking.

---

## Phase 3 – Intelligent Chunking + Metadata Enrichment
**Status:** Completed  
**Goal:** High-quality chunks that preserve meaning and support precise citations

### Tasks
- [x] Implement recursive character text splitter with overlap (`backend/services/chunker.py`)
- [x] Attach rich metadata to every chunk (doc name, page, chunk_id, char bounds)
- [x] Support configurable chunk size and overlap (`config/app.yaml`)
- [x] Generate unique, deterministic chunk IDs (`{doc_id}_p{page}_c{index}`)
- [x] Prevent chunks from crossing page boundaries to guarantee citation fidelity
- [x] Write tests for chunking edge cases in `tests/test_chunker.py` (3/3 tests passing)

### Outcome
Documents are split into meaningful, citable chunks preserving page boundaries.

---

## Phase 4 – Embedding Generation + FAISS Vector Store
**Status:** Completed  
**Goal:** Semantic search foundation

### Tasks
- [x] Implement embedding service with Ollama `nomic-embed-text` and local `sentence-transformers` CPU fallback (`backend/services/embedding_service.py`)
- [x] Create FAISS index with inner-product cosine similarity (`backend/services/vector_store.py`)
- [x] Support adding documents dynamically with metadata
- [x] Support deleting documents and safely rebuilding the index
- [x] Persist FAISS index (`faiss_index.bin`) and metadata (`metadata.pkl`) to disk
- [x] Load existing index automatically on startup

### Outcome
Fast semantic retrieval over all uploaded documents with persistent storage.

---

## Phase 5 – Hybrid Search (Dense + Sparse)
**Status:** Completed  
**Goal:** First major novelty upgrade

### Tasks
- [x] Add BM25 index using `rank_bm25.BM25Okapi` (`backend/services/vector_store.py`)
- [x] Implement hybrid retrieval combining FAISS + BM25 (`backend/services/hybrid_retriever.py`)
- [x] Implement Reciprocal Rank Fusion (RRF) algorithm with configurable `rrf_k`
- [x] Make dense and sparse fusion weights configurable in `config/retrieval.yaml`
- [x] Test retrieval quality in `tests/test_retriever.py` and benchmark in `scripts/evaluate_retrieval.py`

### Outcome
Superior retrieval accuracy balancing semantic meaning with exact keyword terminology.

---

## Phase 6 – Cross-Encoder Reranking
**Status:** Completed  
**Goal:** Second major quality jump

### Tasks
- [x] Integrate cross-encoder model `cross-encoder/ms-marco-MiniLM-L-6-v2` (`backend/services/reranker.py`)
- [x] Rerank the hybrid search results for high precision
- [x] Make top-N after reranking configurable (`config/app.yaml`)
- [x] Handle model loading failures and OpenMP coexistence gracefully on CPU
- [x] Measure improvement in context quality via `scripts/evaluate_retrieval.py` (100% Hit@1)

### Outcome
Higher precision of the context passed to the LLM.

---

## Phase 7 – Core RAG Pipeline + Hallucination Control
**Status:** Completed  
**Goal:** Reliable, grounded question answering

### Tasks
- [x] Build full RAG pipeline: Retrieve → RRF Fuse → Rerank → Prompt → Generate (`backend/services/rag_pipeline.py`)
- [x] Design strong system prompt that forces grounding (`config/prompts.yaml`)
- [x] Implement explicit "I could not find sufficient information in the uploaded documents" refusal behavior
- [x] Add minimum relevance threshold filtering (`min_rerank_score`)
- [x] Integrate Ollama API (`/api/generate`) with graceful offline error reporting
- [x] Write automated tests for hallucination control in `tests/test_rag_pipeline.py`

### Outcome
Answers that stay strictly faithful to the uploaded documents and refuse unsupported queries.

---

## Phase 8 – Source Citations
**Status:** Completed  
**Goal:** Enterprise-grade transparency and verifiability

### Tasks
- [x] Extract document name + page number from retrieved and reranked chunks
- [x] Extract a relevant quote snippet for each citation
- [x] Return structured citations (`CitationResponse`) with every answer
- [x] Display citations cleanly in the Streamlit UI with card styling and relevance scores

### Outcome
Every answer is transparently verifiable by the user down to the exact document, page, and quote.

---

## Phase 9 – Conversation Memory + Multi-turn Context
**Status:** Completed  
**Goal:** Natural follow-up questions

### Tasks
- [x] Implement sliding window conversation history (`backend/services/memory.py`)
- [x] Make memory document-aware and session-isolated per `conversation_id`
- [x] Format conversation context cleanly into LLM prompts
- [x] Support clearing conversation sessions via `DELETE /api/chat/{conversation_id}`
- [x] Test multi-turn conversations thoroughly in `tests/test_rag_pipeline.py`

### Outcome
The assistant understands context across turns while keeping separate conversations isolated.

---

## Phase 10 – Document Management + Multi-Document Intelligence
**Status:** Completed  
**Goal:** Real enterprise usability

### Tasks
- [x] Support uploading multiple PDFs simultaneously
- [x] List currently loaded documents with page count, chunk count, and file size
- [x] Delete documents and cleanly remove their chunks from FAISS and BM25
- [x] Document registry persistence in `data/metadata/documents.json`
- [x] Multi-document retrieval and document filtering support (`doc_ids` parameter)
- [x] Document comparison mode support via targeted retrieval

### Outcome
Users can work with many documents, filter by document, and ask cross-document questions.

---

## Phase 11 – FastAPI Backend + Streamlit Frontend
**Status:** Completed  
**Goal:** Clean full-stack application

### Tasks
- [x] FastAPI REST endpoints:
  - `GET /` - Root status
  - `GET /api/health` - System, Ollama, model, and index health
  - `POST /api/upload` - PDF validation, upload, and indexing
  - `GET /api/documents` - List all indexed documents
  - `GET /api/documents/{doc_id}` - Retrieve single document details
  - `DELETE /api/documents/{doc_id}` - Delete document and purge index
  - `POST /api/chat` - RAG question answering with citations
  - `DELETE /api/chat/{conversation_id}` - Clear conversation memory
- [x] Pydantic models for request validation and response schemas
- [x] CORS middleware, global exception handler, request logging
- [x] Professional Streamlit UI (`frontend/app.py`):
  - Document management sidebar with file upload, document list, and deletion
  - Live system health status indicators (Ollama, Embedding, Docs Indexed)
  - Interactive chat interface with user/assistant bubbles
  - Expandable source citation cards with document name, page, and quote
  - Multi-document selector filter
- [x] Full API integration test suite (`tests/test_api.py` - 6/6 tests passing)

### Outcome
Professional-looking, fully functional full-stack application.

---

## Phase 12 – Dockerization, Polish & Interview Readiness
**Status:** Completed  
**Goal:** Deployable and defendable project

### Tasks
- [x] Production `Dockerfile` for backend service
- [x] `docker-compose.yml` orchestrating backend, frontend, and Ollama services
- [x] Project structure cleanup and verification
- [x] Comprehensive `README.md` with architecture, quickstart, API documentation, and interview guide
- [x] Retrieval quality evaluation benchmark (`scripts/evaluate_retrieval.py` - 100% Hit@1)
- [x] End-to-end smoke test script (`scripts/smoke_test.py`)
- [x] Jupyter experimentation notebook (`notebooks/exploration.ipynb`)
- [x] Full automated test suite passing (22/22 tests across 5 test suites)

### Outcome
A complete, robust, interview-ready enterprise RAG application that can be demonstrated and deployed.

---

## Novelty Checklist (Target 9/10)

- [x] Hybrid search (FAISS + BM25 + RRF)
- [x] Cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`)
- [x] Strong hallucination rejection ("I could not find sufficient information...")
- [x] Page-level + quote citations
- [x] Multi-document reasoning & document filtering
- [x] Document comparison mode
- [x] Conversation memory (session-aware sliding window)
- [x] Clean FastAPI + Streamlit decoupled architecture
- [x] Fully local-first (Ollama `qwen2.5:3b` + `nomic-embed-text` + Sentence-Transformers CPU fallback)
- [x] Docker & Docker Compose containerization

---

## Notes & Decisions Log

| Date       | Decision / Note                                      | Reason |
|------------|------------------------------------------------------|--------|
| 2026-11-10 | Start with Ollama + local models                     | Zero cost + offline demo capability |
| 2026-11-10 | Use hybrid search + reranker                         | Maximize retrieval precision and novelty |
| 2026-11-11 | Set `KMP_DUPLICATE_LIB_OK=TRUE`                      | Resolve Windows OpenMP conflict between PyTorch and FAISS |
| 2026-11-11 | Page-isolated chunking                               | Ensure citations reference precise original PDF page numbers |
| 2026-11-11 | Implement ST CPU fallback for EmbeddingService       | Enables testing and operation even before Ollama models are pulled |
| 2026-11-11 | Full test coverage across 5 suites (22 tests)        | Guarantee enterprise quality and regression prevention |

---

**All 12 Epics Completed.**
