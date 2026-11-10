"""
tests/test_rag_pipeline.py
Unit and integration tests for RAGPipeline, ConversationMemory, and DocumentManager.
"""

import tempfile
from unittest.mock import MagicMock, patch
import pytest

from backend.models.chat import ChatMessage, ChatRequest, ChatResponse
from backend.models.chunk import Chunk, RetrievedChunk
from backend.models.document import Document
from backend.services.document_manager import DocumentManager
from backend.services.memory import ConversationMemory
from backend.services.rag_pipeline import NO_CONTEXT_RESPONSE, RAGPipeline


def test_conversation_memory():
    memory = ConversationMemory()
    state = memory.get_or_create(conversation_id="conv_test_1")

    assert state.conversation_id == "conv_test_1"
    assert len(state.messages) == 0

    memory.add_message("conv_test_1", ChatMessage(role="user", content="Hello"))
    memory.add_message("conv_test_1", ChatMessage(role="assistant", content="Hi there"))

    history = memory.get_history("conv_test_1")
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[1].role == "assistant"

    context_str = memory.get_context_string("conv_test_1")
    assert "User: Hello" in context_str
    assert "Assistant: Hi there" in context_str

    memory.clear("conv_test_1")
    assert len(memory.get_history("conv_test_1")) == 0


def test_document_manager_persistence():
    with tempfile.TemporaryDirectory() as tmp_dir:
        import datetime
        import os

        reg_path = os.path.join(tmp_dir, "documents.json")
        doc_mgr = DocumentManager(registry_path=reg_path)

        doc = Document(
            doc_id="doc_abc",
            filename="handbook.pdf",
            upload_time=datetime.datetime.utcnow(),
            page_count=5,
            chunk_count=12,
            file_size_bytes=1024,
            status="indexed",
        )
        doc_mgr.register_document(doc)

        retrieved = doc_mgr.get_document("doc_abc")
        assert retrieved is not None
        assert retrieved.filename == "handbook.pdf"
        assert retrieved.chunk_count == 12

        # Re-initialize from same file to test persistence
        doc_mgr2 = DocumentManager(registry_path=reg_path)
        assert len(doc_mgr2.list_documents()) == 1

        deleted = doc_mgr2.delete_document("doc_abc")
        assert deleted is True
        assert len(doc_mgr2.list_documents()) == 0


def test_hallucination_control_refuses_when_no_context():
    # Mock retriever and reranker to return no candidates
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = []

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = []

    pipeline = RAGPipeline(
        retriever=mock_retriever,
        reranker=mock_reranker,
        memory=ConversationMemory(),
        document_manager=MagicMock(),
        vector_store=MagicMock(),
    )

    req = ChatRequest(question="What is the quantum encryption protocol?")
    resp = pipeline.answer_question(req)

    assert resp.retrieval_context_found is False
    assert resp.answer == NO_CONTEXT_RESPONSE
    assert len(resp.citations) == 0


@patch.object(RAGPipeline, "_call_ollama")
def test_answer_generation_and_citations(mock_call):
    mock_call.return_value = "Employees receive 20 days of paid vacation per year."

    chunk = Chunk(
        chunk_id="c_1",
        doc_id="doc_1",
        filename="leave_policy.pdf",
        page_number=3,
        text="Employees receive 20 days of paid vacation per calendar year according to section 4.",
    )
    rc = RetrievedChunk(chunk=chunk, fused_score=0.8, rerank_score=0.85)

    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [rc]

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [rc]

    pipeline = RAGPipeline(
        retriever=mock_retriever,
        reranker=mock_reranker,
        memory=ConversationMemory(),
        document_manager=MagicMock(),
        vector_store=MagicMock(),
    )

    req = ChatRequest(question="How many vacation days do employees receive?")
    resp = pipeline.answer_question(req)

    assert resp.retrieval_context_found is True
    assert "20 days" in resp.answer
    assert len(resp.citations) == 1
    assert resp.citations[0].filename == "leave_policy.pdf"
    assert resp.citations[0].page_number == 3
    assert "Employees receive 20 days" in resp.citations[0].quote
