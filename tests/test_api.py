"""
tests/test_api.py
API integration tests using FastAPI TestClient.
"""

import os
from unittest.mock import MagicMock, patch

# Skip heavy lifespan init (RAGPipeline + cross-encoder) during tests
os.environ["TESTING"] = "1"

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.models.chat import ChatResponse
from backend.models.document import Document
from backend.services.rag_pipeline import RAGPipeline


@pytest.fixture
def client():
    # Setup test app state with mock RAGPipeline
    mock_pipeline = MagicMock(spec=RAGPipeline)
    mock_pipeline.get_health.return_value = {
        "status": "healthy",
        "ollama_connected": True,
        "embedding_model_ready": True,
        "llm_model_ready": True,
        "documents_indexed": 1,
        "total_chunks": 5,
        "vector_store_size": 5,
    }
    mock_pipeline.list_documents.return_value = []
    mock_pipeline.memory = MagicMock()
    mock_pipeline.document_manager = MagicMock()

    with TestClient(app) as c:
        c.app.state.rag_pipeline = mock_pipeline
        yield c


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "EnterpriseIQ API"
    assert data["status"] == "online"


def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["documents_indexed"] == 1


def test_upload_invalid_extension(client):
    files = {"file": ("test.txt", b"plain text", "text/plain")}
    response = client.post("/api/upload", files=files)
    assert response.status_code == 400
    assert "Only PDF files are supported" in response.json()["detail"]


def test_chat_empty_question(client):
    payload = {"question": "   "}
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 400
    assert "cannot be empty" in response.json()["detail"]


def test_chat_valid_question(client):
    app.state.rag_pipeline.answer_question.return_value = ChatResponse(
        answer="EnterpriseIQ answers your question.",
        conversation_id="conv_123",
        citations=[],
        retrieval_context_found=True,
        num_chunks_retrieved=2,
    )
    payload = {"question": "What is EnterpriseIQ?"}
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "EnterpriseIQ answers" in data["answer"]


def test_delete_nonexistent_document(client):
    app.state.rag_pipeline.document_manager.get_document.return_value = None
    response = client.delete("/api/documents/non_existent_id")
    assert response.status_code == 404

