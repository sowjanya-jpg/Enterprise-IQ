"""
backend/api/health.py
Health check endpoint reporting system readiness, model readiness, and index stats.
"""

from fastapi import APIRouter, Request

from backend.models.chat import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    """
    Return system health status:
    - Ollama connectivity
    - Embedding model status
    - LLM model readiness
    - Indexed document and chunk counts
    """
    rag_pipeline = request.app.state.rag_pipeline
    health = rag_pipeline.get_health()

    return HealthResponse(
        status=health.get("status", "healthy"),
        ollama_connected=health.get("ollama_connected", False),
        embedding_model_ready=health.get("embedding_model_ready", False),
        llm_model_ready=health.get("llm_model_ready", False),
        documents_indexed=health.get("documents_indexed", 0),
        total_chunks=health.get("total_chunks", 0),
        vector_store_size=health.get("vector_store_size", 0),
    )

