from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel
from .citation import Citation, CitationResponse


@dataclass
class ChatMessage:
    role: str  # "user" | "assistant" | "system"
    content: str
    citations: List[Citation] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ConversationState:
    conversation_id: str
    messages: List[ChatMessage] = field(default_factory=list)
    active_doc_ids: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)


class ChatRequest(BaseModel):
    question: str
    conversation_id: Optional[str] = None
    doc_ids: Optional[list[str]] = None  # None = all docs


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str
    citations: list[CitationResponse]
    retrieval_context_found: bool
    num_chunks_retrieved: int


class HealthResponse(BaseModel):
    status: str
    ollama_connected: bool
    embedding_model_ready: bool
    llm_model_ready: bool
    documents_indexed: int
    total_chunks: int
    vector_store_size: int
