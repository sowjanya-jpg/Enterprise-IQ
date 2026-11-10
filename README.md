# EnterpriseIQ 🧠

> **Enterprise Document Intelligence Platform** — Ask questions about your PDF documents using local LLMs with hybrid RAG retrieval.

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.41-red)](https://streamlit.io)
[![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-orange)](https://ollama.ai)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

---

## 📋 Overview

EnterpriseIQ is a fully local, privacy-first enterprise document intelligence platform. Upload your internal PDF documents and query them using state-of-the-art retrieval-augmented generation (RAG) — all running on your own hardware with no data leaving your network.

**Key principle:** Every answer is grounded in your documents. No hallucinations. Every claim is cited.

---

## ✨ Features

- 📄 **PDF Ingestion** — Upload and process PDF documents with intelligent chunking
- 🔍 **Hybrid Retrieval** — Combines dense (FAISS semantic) and sparse (BM25 keyword) search via Reciprocal Rank Fusion (RRF)
- 🏆 **Cross-Encoder Reranking** — Re-scores retrieved chunks for maximum relevance
- 🤖 **Local LLM** — Runs `qwen2.5:3b` via Ollama; no cloud API keys needed
- 📎 **Grounded Answers** — Every response includes document citations `[Source: file.pdf, Page X]`
- 🚫 **Anti-Hallucination** — System prompt enforces strict grounding and forbids fabrication
- 🖥️ **Streamlit UI** — Clean, intuitive chat interface
- 🌐 **REST API** — Full FastAPI backend for programmatic access
- 🐳 **Docker Ready** — One-command deployment with docker-compose

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Streamlit UI                       │
│              (frontend - port 8501)                  │
└─────────────────┬───────────────────────────────────┘
                  │ HTTP REST
┌─────────────────▼───────────────────────────────────┐
│                FastAPI Backend                       │
│               (backend - port 8000)                  │
│                                                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │
│  │  Upload  │  │   RAG    │  │   Chat/Query     │  │
│  │ Service  │  │Pipeline  │  │    Service       │  │
│  └──────────┘  └────┬─────┘  └────────┬─────────┘  │
│                     │                  │             │
│  ┌──────────────────▼──────────────────▼──────────┐ │
│  │             Retrieval Engine                    │ │
│  │   Dense (FAISS) + Sparse (BM25) → RRF → Rerank │ │
│  └────────────────────────────────────────────────┘ │
└──────────┬──────────────────────────┬───────────────┘
           │                          │
┌──────────▼──────────┐  ┌───────────▼───────────────┐
│   Ollama (port       │  │      Data Storage          │
│   11434)             │  │  data/uploads/  (PDFs)     │
│   - qwen2.5:3b (LLM) │  │  data/vector_store/ (FAISS)│
│   - nomic-embed-text │  │  data/metadata/ (JSON)     │
└─────────────────────┘  └────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| LLM | Ollama / qwen2.5:3b | Latest |
| Embeddings | nomic-embed-text / all-MiniLM-L6-v2 | - |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | - |
| Vector DB | FAISS (IndexFlatIP) | 1.9.0 |
| Sparse Search | BM25 (rank-bm25) | 0.2.2 |
| Backend | FastAPI + Uvicorn | 0.115.5 |
| Frontend | Streamlit | 1.41.1 |
| PDF Parser | PyMuPDF | 1.25.1 |
| LLM Framework | LangChain | 0.3.13 |

---

## 📋 Prerequisites

- **OS**: Windows 11 / macOS / Linux
- **Python**: 3.12.4+
- **RAM**: 8 GB minimum (16 GB recommended)
- **Disk**: 10 GB free (for models)
- **CPU**: Any modern x86-64 (GPU optional but not required)
- **Ollama**: Installed and running

---

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-org/enterpriseIQ.git
cd enterpriseIQ
```

### 2. Create a Virtual Environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment

```bash
cp .env.example .env
# Edit .env as needed (defaults work for local Ollama)
```

### 5. Install Ollama

Download from [https://ollama.ai](https://ollama.ai) and install for your platform.

```bash
# Verify Ollama is running
ollama --version
```

### 6. Pull Required Models

```bash
# LLM (≈2 GB)
ollama pull qwen2.5:3b

# Embedding model (≈274 MB)
ollama pull nomic-embed-text
```

---

## ▶️ Running the Application

### Backend (FastAPI)

```bash
# Activate venv first
uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`.
Interactive docs: `http://localhost:8000/docs`

### Frontend (Streamlit)

```bash
# In a new terminal (venv activated)
streamlit run frontend/app.py --server.port 8501
```

Open `http://localhost:8501` in your browser.

---

## 🐳 Docker Deployment

```bash
# Build and start all services (backend, frontend, ollama)
docker-compose up --build

# Run in background
docker-compose up -d --build

# View logs
docker-compose logs -f backend

# Stop all services
docker-compose down

# Stop and remove volumes
docker-compose down -v
```

> **Note**: First run will download the Ollama Docker image and models, which may take several minutes.

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check — returns system status |
| `GET` | `/api/v1/documents` | List all uploaded documents |
| `POST` | `/api/v1/documents/upload` | Upload a PDF document |
| `DELETE` | `/api/v1/documents/{doc_id}` | Delete a document and its index |
| `POST` | `/api/v1/chat` | Send a query and receive a grounded response |
| `GET` | `/api/v1/chat/history` | Retrieve chat history |
| `DELETE` | `/api/v1/chat/history` | Clear chat history |
| `POST` | `/api/v1/index/rebuild` | Rebuild FAISS + BM25 index |
| `GET` | `/api/v1/index/status` | Check index status |

### Example: Upload a Document

```bash
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@/path/to/your/document.pdf"
```

### Example: Chat Query

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the key financial metrics for Q3?", "top_k": 5}'
```

**Response:**

```json
{
  "answer": "The key financial metrics for Q3 include... [Source: q3_report.pdf, Page 12]",
  "sources": [
    {"filename": "q3_report.pdf", "page": 12, "score": 0.92}
  ],
  "query": "What are the key financial metrics for Q3?",
  "processing_time_ms": 1250
}
```

---

## 💡 Example Usage

1. Start the application (backend + frontend)
2. Navigate to `http://localhost:8501`
3. Click **"Upload Documents"** and upload your PDF files
4. Wait for indexing to complete (progress shown in UI)
5. Type your question in the chat box
6. Receive a cited, grounded answer from your documents

---

## ⚙️ Configuration

All configuration is in the `config/` directory:

| File | Purpose |
|------|---------|
| `config/app.yaml` | Chunk size, retrieval settings, file limits |
| `config/models.yaml` | LLM, embedding, and reranker model settings |
| `config/retrieval.yaml` | Hybrid search weights, FAISS settings |
| `config/prompts.yaml` | System prompts, citation format |

---

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run smoke tests (requires running backend)
python scripts/smoke_test.py

# Evaluate retrieval quality
python scripts/evaluate_retrieval.py

# Rebuild index from scratch
python scripts/build_index.py
```

---

## ⚠️ Limitations

- **PDF only**: Only `.pdf` files are supported (no Word, Excel, images, etc.)
- **Local hardware**: Performance depends on your CPU. `qwen2.5:3b` is optimized for CPU inference but may be slow on older machines.
- **No GPU**: Configured for CPU-only inference. GPU support can be enabled via Ollama settings.
- **Max file size**: 50 MB per PDF. Larger files must be split before upload.
- **Context window**: Limited by the LLM's context window (2048 tokens). Very long documents may require multiple queries.
- **Language**: Optimized for English-language documents.
- **Concurrency**: Single-worker backend; not suitable for high-concurrency production without scaling.
- **Persistence**: Vector index is stored on disk; server restarts do not require re-indexing.

---

## 📁 Project Structure

```
enterpriseIQ/
├── backend/
│   ├── api/          # FastAPI routes and middleware
│   ├── services/     # Business logic (RAG, ingestion, etc.)
│   ├── models/       # Pydantic data models
│   └── utils/        # Helpers, logging
├── config/           # YAML configuration files
├── data/
│   ├── uploads/      # Uploaded PDF files
│   ├── vector_store/ # FAISS index files
│   └── metadata/     # Document metadata JSON
├── scripts/          # Utility scripts
├── notebooks/        # Jupyter exploration notebooks
├── requirements.txt  # Python dependencies
├── docker-compose.yml
├── Dockerfile
└── README.md
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -m 'Add my feature'`)
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
