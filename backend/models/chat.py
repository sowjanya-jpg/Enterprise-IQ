from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Literal, Optional
from pydantic import BaseModel
from .citation import Citation, CitationResponse


@dataclass
class ChatMessage:
    role: str  # "user" | "assistant" | "system"
    content: str
    citations: List[Citation] = field(default_factory=list)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class ConversationState:
    conversation_id: str
    messages: List[ChatMessage] = field(default_factory=list)
    active_doc_ids: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class ChatRequest(BaseModel):
    question: str
    conversation_id: Optional[str] = None
    doc_ids: Optional[list[str]] = None  # None = all docs
    # "qa" = normal grounded answer; "compare" = Document Comparison Mode,
    # which retrieves evidence from each selected document separately.
    mode: Literal["qa", "compare"] = "qa"


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str
    citations: list[CitationResponse]
    retrieval_context_found: bool
    num_chunks_retrieved: int
    mode: Literal["qa", "compare"] = "qa"


class HealthResponse(BaseModel):
    status: str
    ollama_connected: bool
    embedding_model_ready: bool
    llm_model_ready: bool
    documents_indexed: int
    total_chunks: int
    vector_store_size: int
