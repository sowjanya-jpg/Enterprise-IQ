"""
backend/api/chat.py
Conversational question-answering endpoints with citation and grounding support.
"""

from fastapi import APIRouter, HTTPException, Request, status

from backend.models.chat import ChatRequest, ChatResponse
from backend.services.rag_pipeline import OllamaConnectionError
from backend.utils.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["Chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request_body: ChatRequest, request: Request):
    """
    Process user query through the RAG pipeline:
    1. Retrieve candidates via Hybrid Search (Dense + Sparse)
    2. Rerank via Cross-Encoder
    3. Verify grounding threshold (refuse if unsupported)
    4. Generate grounded answer via Ollama with conversation context
    5. Return structured citations (document, page, quote)
    """
    if not request_body.question or not request_body.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty",
        )

    if len(request_body.question) > 2000:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question exceeds maximum allowed length of 2000 characters",
        )

    rag_pipeline = request.app.state.rag_pipeline

    try:
        response = rag_pipeline.answer_question(request_body)
        return response
    except OllamaConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error("Chat error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating answer: {exc}",
        )


@router.delete("/chat/{conversation_id}")
async def clear_conversation(conversation_id: str, request: Request):
    """Clear conversation history for a specific conversation session."""
    rag_pipeline = request.app.state.rag_pipeline
    rag_pipeline.memory.clear(conversation_id)
    return {
        "status": "success",
        "message": f"Conversation {conversation_id} cleared",
    }

