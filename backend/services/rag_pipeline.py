"""
RAGPipeline – master orchestrator that wires together all services.
"""
from __future__ import annotations

import datetime
import logging
import os
from typing import Dict, List, Optional

import requests

from backend.config import get_config
from backend.models.chat import ChatMessage, ChatRequest, ChatResponse
from backend.models.citation import Citation, CitationResponse
from backend.models.document import Document
from backend.services.chunker import TextChunker
from backend.services.document_manager import DocumentManager
from backend.services.embedding_service import EmbeddingService, get_embedding_service
from backend.services.hybrid_retriever import HybridRetriever
from backend.services.memory import ConversationMemory
from backend.services.pdf_processor import PDFProcessor
from backend.services.reranker import CrossEncoderReranker, get_reranker
from backend.services.vector_store import HybridVectorStore
from backend.utils.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NO_CONTEXT_RESPONSE = (
    "I could not find sufficient information in the uploaded documents to "
    "answer this question. Please ensure the relevant documents have been "
    "uploaded and indexed."
)

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
OLLAMA_DEFAULT_MODEL = "qwen2.5:3b"


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class OllamaConnectionError(RuntimeError):
    """Raised when the Ollama HTTP endpoint cannot be reached."""


# ---------------------------------------------------------------------------
# RAGPipeline
# ---------------------------------------------------------------------------

class RAGPipeline:
    """End-to-end RAG pipeline that orchestrates all backend services."""

    def __init__(
        self,
        vector_store: Optional[HybridVectorStore] = None,
        retriever: Optional[HybridRetriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        memory: Optional[ConversationMemory] = None,
        document_manager: Optional[DocumentManager] = None,
    ):
        self.config = get_config()

        self.vector_store = vector_store if vector_store is not None else HybridVectorStore()
        self.retriever = retriever if retriever is not None else HybridRetriever(vector_store=self.vector_store)
        self.reranker = reranker if reranker is not None else get_reranker()
        self.memory = memory if memory is not None else ConversationMemory()
        self.document_manager = document_manager if document_manager is not None else DocumentManager()
        self.embedding_service = get_embedding_service()

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest_document(self, pdf_path: str, doc_id: str, filename: str) -> Document:
        """Extract, chunk, embed and index a PDF document.

        Returns an updated ``Document`` instance.
        """
        # 1. Extract pages
        pdf_processor = PDFProcessor()
        pages = pdf_processor.extract_pages(pdf_path)

        # 2. Chunk
        chunker = TextChunker()
        chunks = chunker.chunk_document(pages, doc_id, filename)

        # 3. Embed
        chunk_texts = [c.text for c in chunks]
        embeddings = self.embedding_service.embed_texts(chunk_texts)

        # Save embeddings in chunk objects for potential index rebuilding
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb

        # 4. Index
        self.vector_store.add_document(chunks, embeddings)

        # 5. Build Document record
        file_size = os.path.getsize(pdf_path) if os.path.exists(pdf_path) else 0
        doc = Document(
            doc_id=doc_id,
            filename=filename,
            upload_time=datetime.datetime.utcnow(),
            page_count=len(pages),
            chunk_count=len(chunks),
            file_size_bytes=file_size,
            status="indexed",
        )

        # 6. Register
        self.document_manager.register_document(doc)
        logger.info("Successfully ingested document %s (%s)", filename, doc_id)
        return doc

    # ------------------------------------------------------------------
    # Question answering
    # ------------------------------------------------------------------

    def answer_question(self, request: ChatRequest) -> ChatResponse:
        """Retrieve context, build prompt, call Ollama, return ChatResponse."""
        query: str = request.question
        conversation_id: Optional[str] = getattr(request, "conversation_id", None)
        doc_ids: Optional[List[str]] = getattr(request, "doc_ids", None)

        # 1. Conversation history
        state = self.memory.get_or_create(conversation_id)
        actual_conv_id = state.conversation_id
        history_str = self.memory.get_context_string(actual_conv_id)

        # 2. Retrieve candidates
        top_k = getattr(self.config, "top_k_retrieval", 20)
        candidates = self.retriever.retrieve(query, top_k=top_k, doc_ids=doc_ids)

        # 3. Rerank
        top_n = getattr(self.config, "top_n_rerank", 5)
        if candidates:
            reranked = self.reranker.rerank(query, candidates, top_n=top_n)
        else:
            reranked = []

        # 4. Hallucination guard – no context or low confidence
        min_score = getattr(self.config, "min_rerank_score", 0.1)
        scores = [getattr(r, "rerank_score", 0.0) for r in reranked]
        max_score = max(scores) if scores else -1.0

        if not reranked or max_score < min_score:
            no_ctx_response = ChatResponse(
                answer=NO_CONTEXT_RESPONSE,
                citations=[],
                retrieval_context_found=False,
                conversation_id=actual_conv_id,
                num_chunks_retrieved=len(reranked),
            )
            # Store user turn and refusal in memory
            self.memory.add_message(
                actual_conv_id,
                ChatMessage(role="user", content=query),
            )
            self.memory.add_message(
                actual_conv_id,
                ChatMessage(role="assistant", content=NO_CONTEXT_RESPONSE),
            )
            return no_ctx_response

        # 5. Build context string
        context_parts: List[str] = []
        for chunk in reranked:
            fn = getattr(chunk, "filename", getattr(chunk, "doc_id", "unknown"))
            pg = getattr(chunk, "page_number", "?")
            text = getattr(chunk, "text", "")
            context_parts.append(f"[Source: {fn}, Page {pg}]\n{text}")
        context_str = "\n\n".join(context_parts)

        # 6. Prompt
        system_prompt = self._get_system_prompt()
        prompt = self._build_prompt(system_prompt, history_str, context_str, query)

        # 7. Call Ollama
        answer = self._call_ollama(prompt)

        # 8. Extract citations
        citations: List[CitationResponse] = []
        for chunk in reranked:
            text = getattr(chunk, "text", "")
            quote = text[:150].strip()
            score = float(getattr(chunk, "rerank_score", getattr(chunk, "fused_score", 0.0)))
            citations.append(
                CitationResponse(
                    filename=str(getattr(chunk, "filename", getattr(chunk, "doc_id", "unknown"))),
                    page_number=int(getattr(chunk, "page_number", 1) or 1),
                    quote=quote,
                    relevance_score=score,
                )
            )

        # 9. Store messages in memory
        user_msg = ChatMessage(role="user", content=query)
        assistant_msg = ChatMessage(role="assistant", content=answer)
        self.memory.add_message(actual_conv_id, user_msg)
        self.memory.add_message(actual_conv_id, assistant_msg)

        # 10. Return
        return ChatResponse(
            answer=answer,
            conversation_id=actual_conv_id,
            citations=citations,
            retrieval_context_found=True,
            num_chunks_retrieved=len(reranked),
        )

    # ------------------------------------------------------------------
    # Document management pass-throughs
    # ------------------------------------------------------------------

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document from the vector store, registry, and disk."""
        doc = self.document_manager.get_document(doc_id)
        filename = doc.filename if doc else None

        self.vector_store.delete_document(doc_id)
        self.document_manager.delete_document(doc_id)

        # Remove PDF from uploads
        if filename:
            upload_dir = getattr(self.config, "upload_dir", "data/uploads")
            fpath = os.path.join(upload_dir, filename)
            if os.path.exists(fpath):
                try:
                    os.remove(fpath)
                except Exception as exc:
                    logger.warning("Could not delete file %s: %s", fpath, exc)

        return True

    def list_documents(self) -> List[Document]:
        return self.document_manager.list_documents()

    def get_health(self) -> dict:
        """Return a health status dictionary."""
        health: Dict[str, object] = {
            "status": "healthy",
            "ollama_connected": False,
            "embedding_model_ready": False,
            "llm_model_ready": False,
            "documents_indexed": len(self.document_manager.list_documents()),
            "total_chunks": len(self.vector_store),
            "vector_store_size": len(self.vector_store),
        }

        # Check Ollama
        try:
            resp = requests.get("http://localhost:11434/api/tags", timeout=3)
            health["ollama_connected"] = resp.status_code == 200
            if resp.status_code == 200:
                tags = resp.json().get("models", [])
                model_names = [m.get("name", "") for m in tags]
                target_llm = getattr(self.config, "llm_model", OLLAMA_DEFAULT_MODEL)
                target_emb = getattr(self.config, "embedding_model", "nomic-embed-text")
                health["llm_model_ready"] = any(target_llm in m for m in model_names)
                health["embedding_model_ready"] = any(target_emb in m for m in model_names)
        except Exception:
            health["ollama_connected"] = False

        # If sentence-transformers is available, embedding is always ready
        if not health["embedding_model_ready"]:
            health["embedding_model_ready"] = self.embedding_service.is_ready()

        return health

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_system_prompt(self) -> str:
        try:
            return self.config.system_prompt
        except AttributeError:
            return (
                "You are EnterpriseIQ, an AI assistant that answers questions "
                "strictly based on the provided document context. Never fabricate "
                "information. Always cite your sources."
            )

    def _build_prompt(
        self,
        system_prompt: str,
        history: str,
        context: str,
        question: str,
    ) -> str:
        parts = [system_prompt]
        if history:
            parts.append(f"CONVERSATION HISTORY:\n{history}")
        parts.append(f"RELEVANT DOCUMENT CONTEXT:\n{context}")
        parts.append(f"USER QUESTION: {question}")
        parts.append("INSTRUCTIONS: Answer based ONLY on the context above. Cite sources.")
        return "\n\n".join(parts)

    def _call_ollama(self, prompt: str) -> str:
        """POST to Ollama /api/generate and return the response text."""
        model = getattr(self.config, "llm_model", OLLAMA_DEFAULT_MODEL)
        base_url = getattr(self.config, "llm_base_url", "http://localhost:11434")
        url = f"{base_url.rstrip('/')}/api/generate"

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 2048},
        }

        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "")
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {url}. "
                "Please ensure Ollama is installed and running (`ollama serve`)."
            ) from exc
        except requests.Timeout as exc:
            raise OllamaConnectionError(
                "Ollama request timed out. The model may still be loading."
            ) from exc
        except requests.HTTPError as exc:
            raise OllamaConnectionError(
                f"Ollama returned an error response: {exc}"
            ) from exc
