# EnterpriseIQ – AI-Powered Enterprise Knowledge Assistant
**Technical Architecture Document**

**Version:** 1.0  
**Last updated:** 2026-11-10  
**Language / Runtime:** Python 3.11+ · Ollama · LangChain · FAISS · Sentence-Transformers · Streamlit · FastAPI · PyMuPDF · rank_bm25  
**Architecture style:** Production-oriented Retrieval-Augmented Generation (RAG) system with hybrid retrieval, cross-encoder reranking, strong grounding, multi-document reasoning, and source-level citations

---

## 1. System Overview

### Purpose

EnterpriseIQ is an enterprise-grade knowledge assistant designed for organizations that maintain large collections of internal documents (employee handbooks, SOPs, technical manuals, HR policies, financial reports, product documentation, compliance documents, etc.).

Users upload multiple PDF documents and interact with the system using natural language. The system retrieves the most relevant information, generates grounded answers, and provides precise source citations (document name + page number + quote).

### Core Innovation (Novelty Target: 9/10)

Unlike basic PDF chatbots, EnterpriseIQ implements:

1. **Hybrid Retrieval** — Dense (FAISS) + Sparse (BM25) search with Reciprocal Rank Fusion (RRF)
2. **Cross-Encoder Reranking** — Significant precision improvement over pure vector search
3. **Strong Hallucination Control** — Explicit “I could not find sufficient information…” behavior when context is weak
4. **Rich Source Citations** — Document name + page number + relevant quote snippet
5. **Multi-Document Intelligence** — Questions that span multiple uploaded documents
6. **Document Comparison Mode** — Compare policies across different versions of documents
7. **Conversation Memory** — Natural follow-up questions with document-aware context
8. **Fully Local-First** — Runs completely offline using Ollama (no paid API required)

### High-Level Responsibilities

| Responsibility                      | Owner                          |
|-------------------------------------|--------------------------------|
| PDF upload & text extraction        | PDF Processor (PyMuPDF)        |
| Intelligent chunking + metadata     | Chunker service                |
| Embedding generation                | Embedding Service              |
| Vector + keyword storage            | Hybrid Vector Store            |
| Retrieval + fusion + reranking      | Hybrid Retriever + Reranker    |
| Answer generation + grounding       | RAG Pipeline                   |
| Conversation state                  | Memory Manager                 |
| Document lifecycle                  | Document Manager               |
| API layer                           | FastAPI                        |
| Interactive UI                      | Streamlit                      |

---

## 2. Architecture Breakdown

### Major Components

**PDF Processor** (`backend/services/pdf_processor.py`)  
Extracts text page-by-page using PyMuPDF. Preserves accurate page numbers and performs basic cleaning (headers/footers, excessive whitespace).

**Chunker** (`backend/services/chunker.py`)  
Recursive character text splitting with configurable overlap. Every chunk carries rich metadata: document name, page number, chunk ID, and parent document ID.

**Embedding Service** (`backend/services/embedding_service.py`)  
Generates dense embeddings using Ollama (`nomic-embed-text`) or Sentence-Transformers. Designed so the embedding model can be swapped via configuration.

**Hybrid Vector Store** (`backend/services/vector_store.py`)  
- Dense index: FAISS  
- Sparse index: BM25 (rank_bm25)  
Supports dynamic add / delete / list of documents and persistence to disk.

**Hybrid Retriever** (`backend/services/hybrid_retriever.py`)  
Performs both dense and sparse retrieval, fuses results using Reciprocal Rank Fusion (RRF), and returns ranked candidates.

**Reranker** (`backend/services/reranker.py`)  
Cross-encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) that re-scores the fused candidates for higher precision.

**RAG Pipeline** (`backend/services/rag_pipeline.py`)  
Orchestrates the full flow:  
Retrieve → Rerank → Construct prompt (with conversation history) → LLM generation → Citation extraction → Hallucination / confidence check.

**Memory Manager** (`backend/services/memory.py`)  
Maintains conversation history and tracks which documents are currently loaded. Enables natural multi-turn dialogue.

**Document Manager** (`backend/services/document_manager.py`)  
Handles upload, deletion, listing, and re-indexing of documents.

**FastAPI Backend**  
Clean REST API with endpoints for upload, chat, document management, and health checks.

**Streamlit Frontend**  
Interactive chat interface with document sidebar, source display, and upload capability.

---

## 3. Domain Model

### Key Entities

```python
@dataclass
class Document:
    doc_id: str
    filename: str
    upload_time: datetime
    page_count: int
    chunk_count: int
    status: str               # "indexed" | "processing" | "error"

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    text: str
    embedding: Optional[np.ndarray] = None

@dataclass
class RetrievedChunk:
    chunk: Chunk
    dense_score: float
    sparse_score: float
    fused_score: float
    rerank_score: float

@dataclass
class Citation:
    filename: str
    page_number: int
    quote: str
    relevance_score: float

@dataclass
class ChatMessage:
    role: str                 # "user" | "assistant"
    content: str
    citations: List[Citation]
    timestamp: datetime

@dataclass
class ConversationState:
    conversation_id: str
    messages: List[ChatMessage]
    active_doc_ids: List[str]
```

---

## 4. Execution Flows

### Document Ingestion Pipeline

```
PDF Upload
    ↓
Text Extraction (page-by-page with PyMuPDF)
    ↓
Text Cleaning
    ↓
Chunking + Metadata Enrichment
    ↓
Embedding Generation
    ↓
FAISS Index Update + BM25 Index Update
    ↓
Metadata Registry Update
```

### Question-Answering Pipeline (RAG)

```
User Question
    ↓
Query Embedding
    ↓
Hybrid Retrieval (FAISS + BM25)
    ↓
Reciprocal Rank Fusion
    ↓
Cross-Encoder Reranking
    ↓
Context Assembly + Conversation History
    ↓
Prompt Construction
    ↓
LLM Generation (Ollama)
    ↓
Citation Extraction + Grounding Check
    ↓
Final Answer + Sources
```

---

## 5. Hybrid Retrieval + Reranking

- **Dense retrieval**: FAISS (cosine similarity)
- **Sparse retrieval**: BM25
- **Fusion**: Reciprocal Rank Fusion (RRF)
- **Reranking**: Cross-encoder scores the top candidates
- **Final context**: Top 4–6 chunks after reranking are passed to the LLM

This combination delivers significantly better results than pure vector search, especially on technical terminology and exact policy language.

---

## 6. Hallucination Control & Grounding

- Strict system prompt that forces the model to answer **only** from the provided context
- Explicit instruction to respond with “I could not find sufficient information in the uploaded documents” when the context is insufficient
- Optional minimum relevance threshold on reranker scores
- Citation extraction requires the model to reference real retrieved chunks

---

## 7. Conversation Memory

- Sliding window of recent messages
- Document-aware context (system knows which documents are currently loaded)
- Correct resolution of follow-up questions (“What about eligibility?”)

---

## 8. Key Design Decisions

| Decision                              | Rationale |
|---------------------------------------|---------|
| Local-first (Ollama)                  | Zero API cost, full control, offline demo capability |
| Hybrid search + RRF                   | Major quality improvement over pure dense retrieval |
| Cross-encoder reranking               | Higher precision of context sent to the LLM |
| Page-level + quote citations          | Enterprise requirement for verifiability and trust |
| FastAPI + Streamlit separation        | Clean architecture that is easy to explain in interviews |
| Metadata-rich chunks                  | Enables precise citations and multi-document reasoning |
| Explicit “I don’t know” path          | Strong reduction in hallucination risk |

---

## 9. Failure & Edge Case Handling

| Failure Mode                        | Strategy |
|-------------------------------------|----------|
| Empty or scanned PDF                | Detect low text density → warn user |
| Very large documents                | Controlled chunk size + progress feedback |
| No relevant context found           | Return grounded “insufficient information” response |
| Embedding / FAISS failure           | Clear error message + graceful degradation |
| Ollama model not available          | Health check + startup error with guidance |
| Concurrent document uploads         | Sequential index updates (lock or queue) |

---

## 10. Frontend (Streamlit)

- Chat interface with message history
- Document upload panel
- List of currently loaded documents (with delete option)
- Source citations displayed under every answer
- System status indicators (model loaded, number of documents, index size)

---

## 11. Security & Operational Considerations

- All uploaded files remain local
- No external LLM API calls by default
- Filename sanitization on upload
- Simple sequential updates to the vector store
- Health endpoint exposes readiness and document count

---

## 12. Project Structure

```
EnterpriseIQ/
├── ARCHITECTURE.md
├── TASKS.md
├── README.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── config/
│   ├── app.yaml
│   ├── models.yaml
│   ├── retrieval.yaml
│   └── prompts.yaml
├── backend/
│   ├── main.py
│   ├── api/
│   │   ├── upload.py
│   │   ├── chat.py
│   │   ├── documents.py
│   │   └── health.py
│   ├── services/
│   │   ├── pdf_processor.py
│   │   ├── chunker.py
│   │   ├── embedding_service.py
│   │   ├── vector_store.py
│   │   ├── hybrid_retriever.py
│   │   ├── reranker.py
│   │   ├── rag_pipeline.py
│   │   ├── memory.py
│   │   └── document_manager.py
│   ├── models/
│   └── utils/
├── frontend/
│   └── app.py
├── data/
│   ├── uploads/
│   ├── vector_store/
│   └── metadata/
├── scripts/
├── tests/
└── notebooks/
```

---

## 13. Suggested Future Improvements

**Already prioritized (high novelty)**  
- Hybrid search + RRF  
- Cross-encoder reranking  
- Strong grounding + “I don’t know”  
- Multi-document comparison  
- Rich citations  
- Document-aware memory  

**Future high-value additions**  
- Query rewriting / HyDE  
- Adaptive chunking by document type  
- Retrieval + faithfulness evaluation suite  
- Basic user sessions / authentication  
- Support for DOCX and Markdown  
- Streaming responses with progressive citations  

---

**End of Architecture Document**
