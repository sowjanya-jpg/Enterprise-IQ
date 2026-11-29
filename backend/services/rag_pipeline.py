"""
RAGPipeline – master orchestrator that wires together all services.
"""
from __future__ import annotations

import datetime
import logging
import os
import re
from typing import Dict, List, Optional, Tuple

import requests

# LangChain's Ollama integration is the primary LLM client; a direct HTTP call
# to Ollama's /api/generate is kept as a fallback when it is not installed.
try:
    from langchain_ollama import OllamaLLM

    LANGCHAIN_OLLAMA_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on installed extras
    OllamaLLM = None  # type: ignore[assignment]
    LANGCHAIN_OLLAMA_AVAILABLE = False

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

COMPARISON_NEEDS_TWO_DOCS_RESPONSE = (
    "Document Comparison Mode needs at least two indexed documents. "
    "Upload or select two or more documents and ask again."
)

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
OLLAMA_DEFAULT_MODEL = "qwen2.5:3b"

# Matches citations the model writes, e.g. "[Source: policy.pdf, Page 4]".
_CITATION_RE = re.compile(r"\[Source:\s*([^,\]]+?)\s*,\s*Page\s*(\d+)", re.IGNORECASE)

# Questions this short are treated as follow-ups ("What about eligibility?")
# and are expanded with the previous user question before retrieval.
_FOLLOW_UP_MAX_WORDS = 6

# Recognises the model's own "not in the documents" reply. Only applied to short
# answers, so a partial answer that mentions a gap keeps its citations.
_MODEL_DECLINED_RE = re.compile(
    r"could not find sufficient information"
    r"|(?:is )?not (?:available |found |contained )?in the (?:uploaded |provided )?documents?"
    r"|does not (?:contain|provide) any information",
    re.IGNORECASE,
)
_MODEL_DECLINED_MAX_CHARS = 300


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
        self._llm = None  # lazily-built LangChain OllamaLLM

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
            upload_time=datetime.datetime.now(datetime.timezone.utc),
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
        mode: str = getattr(request, "mode", "qa") or "qa"

        # 1. Conversation history + document-aware state
        state = self.memory.get_or_create(conversation_id)
        actual_conv_id = state.conversation_id
        history_str = self.memory.get_context_string(actual_conv_id)

        loaded_docs = self._loaded_documents(doc_ids)
        state.active_doc_ids = [d_id for d_id, _ in loaded_docs]
        loaded_filenames = [fn for _, fn in loaded_docs]

        # Follow-up questions ("What about eligibility?") are expanded with the
        # previous user question so retrieval has enough to go on.
        retrieval_query = self._build_retrieval_query(query, actual_conv_id)
        prompt_question = query
        if retrieval_query != query:
            previous = retrieval_query[: -len(query)].strip()
            prompt_question = f"{query} (follow-up to the previous question: \"{previous}\")"

        # 2–3. Retrieve + rerank
        if mode == "compare":
            if len(loaded_docs) < 2:
                return self._refuse(
                    actual_conv_id, query, COMPARISON_NEEDS_TWO_DOCS_RESPONSE, mode, 0
                )
            reranked = self._retrieve_for_comparison(retrieval_query, loaded_docs)
        else:
            reranked = self._retrieve_and_rerank(retrieval_query, doc_ids)

        # 4. Hallucination guard – no context or low confidence
        min_score = getattr(self.config, "min_rerank_score", 0.1)
        scores = [getattr(r, "rerank_score", 0.0) for r in reranked]
        max_score = max(scores) if scores else -1.0

        if not reranked or max_score < min_score:
            return self._refuse(actual_conv_id, query, NO_CONTEXT_RESPONSE, mode, len(reranked))

        # 5. Build context string
        context_parts: List[str] = []
        for chunk in reranked:
            fn = getattr(chunk, "filename", getattr(chunk, "doc_id", "unknown"))
            pg = getattr(chunk, "page_number", "?")
            text = getattr(chunk, "text", "")
            context_parts.append(f"[Source: {fn}, Page {pg}]\n{text}")
        context_str = "\n\n".join(context_parts)

        # 6. Prompt
        prompt = self._build_prompt(
            history=history_str,
            context=context_str,
            question=prompt_question,
            mode=mode,
            loaded_filenames=loaded_filenames,
        )

        # 7. Call Ollama
        answer = self._call_ollama(prompt)

        # 8. Extract citations – only chunks the model actually referenced.
        # If the model itself declined, attach no sources: citing chunks for a
        # refusal would suggest the answer was supported.
        model_declined = (
            len(answer.strip()) <= _MODEL_DECLINED_MAX_CHARS
            and bool(_MODEL_DECLINED_RE.search(answer))
        )
        citations = [] if model_declined else self._extract_citations(answer, reranked)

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
            retrieval_context_found=not model_declined,
            num_chunks_retrieved=len(reranked),
            mode=mode,
        )

    # ------------------------------------------------------------------
    # Retrieval helpers
    # ------------------------------------------------------------------

    def _retrieve_and_rerank(
        self, query: str, doc_ids: Optional[List[str]], top_n: Optional[int] = None
    ) -> list:
        top_k = getattr(self.config, "top_k_retrieval", 20)
        if top_n is None:
            top_n = getattr(self.config, "top_n_rerank", 5)
        candidates = self.retriever.retrieve(query, top_k=top_k, doc_ids=doc_ids)
        if not candidates:
            return []
        return self.reranker.rerank(query, candidates, top_n=top_n)

    def _retrieve_for_comparison(
        self, query: str, loaded_docs: List[Tuple[str, str]]
    ) -> list:
        """Retrieve evidence from each document separately.

        A single global search tends to return chunks from whichever document
        matches best, which starves the comparison of the other side. Searching
        per document guarantees every document contributes evidence.
        """
        top_n = getattr(self.config, "top_n_rerank", 5)
        per_doc = max(2, top_n // len(loaded_docs))
        min_score = getattr(self.config, "min_rerank_score", 0.1)
        combined: list = []
        for d_id, _ in loaded_docs:
            hits = self._retrieve_and_rerank(query, [d_id], top_n=per_doc)
            # Drop off-topic chunks, but always keep each document's best match
            # so the model can say what that document does (or does not) cover.
            relevant = [h for h in hits if getattr(h, "rerank_score", 0.0) >= min_score]
            combined.extend(relevant or hits[:1])
        # Group by document, then page, so the prompt reads document by document.
        combined.sort(
            key=lambda c: (
                str(getattr(c, "filename", "")),
                int(getattr(c, "page_number", 0) or 0),
            )
        )
        return combined

    def _loaded_documents(self, doc_ids: Optional[List[str]]) -> List[Tuple[str, str]]:
        """Return (doc_id, filename) pairs for the documents in scope."""
        try:
            docs = list(self.document_manager.list_documents())
        except Exception:
            return [(d, d) for d in (doc_ids or [])]
        pairs = [
            (str(getattr(d, "doc_id", "")), str(getattr(d, "filename", "")))
            for d in docs
        ]
        if doc_ids:
            wanted = set(doc_ids)
            known = {d_id for d_id, _ in pairs}
            pairs = [p for p in pairs if p[0] in wanted]
            # Keep ids the registry does not know about, so filtering still applies.
            pairs.extend((d, d) for d in doc_ids if d not in known)
        return pairs

    def _build_retrieval_query(self, query: str, conversation_id: str) -> str:
        if len(query.split()) > _FOLLOW_UP_MAX_WORDS:
            return query
        history = self.memory.get_history(conversation_id)
        previous_user = next(
            (m.content for m in reversed(history) if getattr(m, "role", "") == "user"),
            None,
        )
        return f"{previous_user} {query}" if previous_user else query

    def _refuse(
        self, conv_id: str, query: str, message: str, mode: str, num_chunks: int
    ) -> ChatResponse:
        self.memory.add_message(conv_id, ChatMessage(role="user", content=query))
        self.memory.add_message(conv_id, ChatMessage(role="assistant", content=message))
        return ChatResponse(
            answer=message,
            citations=[],
            retrieval_context_found=False,
            conversation_id=conv_id,
            num_chunks_retrieved=num_chunks,
            mode=mode,
        )

    @staticmethod
    def _extract_citations(answer: str, reranked: list) -> List[CitationResponse]:
        """Build citations for the retrieved chunks the answer actually cites.

        If the model cited nothing in the expected format, fall back to every
        retrieved chunk so the user can still verify the answer.
        """
        cited = {
            (fn.strip().lower(), int(pg)) for fn, pg in _CITATION_RE.findall(answer or "")
        }

        def _key(c) -> Tuple[str, int]:
            return (
                str(getattr(c, "filename", "")).strip().lower(),
                int(getattr(c, "page_number", 1) or 1),
            )

        selected = [c for c in reranked if _key(c) in cited] if cited else []
        if not selected:
            selected = list(reranked)

        citations: List[CitationResponse] = []
        for chunk in selected:
            text = getattr(chunk, "text", "")
            score = float(getattr(chunk, "rerank_score", getattr(chunk, "fused_score", 0.0)))
            citations.append(
                CitationResponse(
                    filename=str(getattr(chunk, "filename", getattr(chunk, "doc_id", "unknown"))),
                    page_number=int(getattr(chunk, "page_number", 1) or 1),
                    quote=RAGPipeline._best_quote(text, answer),
                    relevance_score=score,
                )
            )
        return citations

    @staticmethod
    def _best_quote(text: str, answer: str, max_chars: int = 220) -> str:
        """Return the sentence(s) of *text* that best support *answer*.

        Sentences are scored by how many of the answer's content words they
        contain; the best one is returned, extended with the following
        sentence while it fits in *max_chars*.
        """
        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+|\n(?=\d+(?:\.\d+)*\s)", text) if s.strip()
        ]
        if not sentences:
            return text[:max_chars].strip()

        def words(s: str) -> set:
            return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3 or w.isdigit()}

        answer_words = words(_CITATION_RE.sub("", answer or ""))
        best = max(range(len(sentences)), key=lambda i: len(words(sentences[i]) & answer_words))
        quote = sentences[best]
        if best + 1 < len(sentences) and len(quote) + 1 + len(sentences[best + 1]) <= max_chars:
            quote = f"{quote} {sentences[best + 1]}"
        quote = " ".join(quote.split())
        return quote if len(quote) <= max_chars else quote[: max_chars - 1].rstrip() + "…"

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

        # Check Ollama (honours OLLAMA_BASE_URL, e.g. http://ollama:11434 in Docker)
        base_url = str(getattr(self.config, "llm_base_url", "http://localhost:11434"))
        try:
            resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=3)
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

    def _get_comparison_prompt(self) -> str:
        try:
            return self.config.comparison_prompt
        except AttributeError:
            return (
                "Compare the documents on: {query}\n"
                "Use ONLY the context below and cite every claim.\n\nCONTEXT:\n{context}"
            )

    def _build_prompt(
        self,
        history: str,
        context: str,
        question: str,
        mode: str = "qa",
        loaded_filenames: Optional[List[str]] = None,
    ) -> str:
        """Assemble the final prompt.

        The configured prompts contain ``{context}`` (and ``{query}`` for
        comparisons) placeholders. They are filled with ``str.replace`` rather
        than ``str.format`` because the templates may contain other braces.
        """
        template = self._get_comparison_prompt() if mode == "compare" else self._get_system_prompt()
        has_context_slot = "{context}" in template
        prompt_head = template.replace("{context}", context).replace("{query}", question)

        parts = [prompt_head]
        if loaded_filenames:
            parts.append("DOCUMENTS IN SCOPE: " + ", ".join(loaded_filenames))
        if history:
            parts.append(f"CONVERSATION HISTORY:\n{history}")
        if not has_context_slot:
            parts.append(f"RELEVANT DOCUMENT CONTEXT:\n{context}")
        if mode == "compare":
            task = (
                "Compare what each document says. If a document does not address "
                "a point, state that explicitly for that document. "
            )
        else:
            task = ""
        # Instructions go before the question, and the question goes last.
        # Small local models tend to echo the last sentence they read, so the
        # refusal wording is deliberately not quoted here (it caused refusals
        # even when the answer was in the context).
        parts.append(
            f"INSTRUCTIONS: {task}Use ONLY the context above and cite every claim as "
            "[Source: <filename>, Page <page_number>]. If the context does not "
            "contain the answer, say that the information is not in the uploaded documents."
        )
        parts.append(f"QUESTION: {question}\nANSWER:")
        return "\n\n".join(parts)

    def _get_llm(self):
        """Build (once) the LangChain Ollama LLM client."""
        if self._llm is None:
            self._llm = OllamaLLM(
                model=getattr(self.config, "llm_model", OLLAMA_DEFAULT_MODEL),
                base_url=getattr(self.config, "llm_base_url", "http://localhost:11434"),
                temperature=float(getattr(self.config, "llm_temperature", 0.1)),
                num_predict=int(getattr(self.config, "llm_max_tokens", 2048)),
            )
        return self._llm

    def _call_ollama(self, prompt: str) -> str:
        """Generate an answer with Ollama.

        Uses LangChain's ``OllamaLLM`` when installed, otherwise POSTs directly
        to Ollama's /api/generate endpoint.
        """
        if LANGCHAIN_OLLAMA_AVAILABLE:
            try:
                return str(self._get_llm().invoke(prompt))
            except Exception as exc:
                raise OllamaConnectionError(
                    f"Ollama generation via LangChain failed: {exc}. "
                    "Please ensure Ollama is running (`ollama serve`) and the "
                    "model has been pulled."
                ) from exc

        model = getattr(self.config, "llm_model", OLLAMA_DEFAULT_MODEL)
        base_url = getattr(self.config, "llm_base_url", "http://localhost:11434")
        url = f"{base_url.rstrip('/')}/api/generate"

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": float(getattr(self.config, "llm_temperature", 0.1)),
                "num_predict": int(getattr(self.config, "llm_max_tokens", 2048)),
            },
        }

        try:
            response = requests.post(
                url, json=payload, timeout=int(getattr(self.config, "llm_timeout", 120))
            )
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
