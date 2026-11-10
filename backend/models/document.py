from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from pydantic import BaseModel


@dataclass
class Document:
    doc_id: str
    filename: str
    upload_time: datetime
    page_count: int
    chunk_count: int
    file_size_bytes: int
    status: str  # "indexed" | "processing" | "error"
    error_message: Optional[str] = None


class DocumentResponse(BaseModel):
    doc_id: str
    filename: str
    upload_time: str
    page_count: int
    chunk_count: int
    file_size_mb: float
    status: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total_count: int
    total_chunks: int
