from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    text: str
    char_start: int = 0
    char_end: int = 0
    embedding: Optional[np.ndarray] = None


@dataclass
class RetrievedChunk:
    chunk: Chunk
    dense_score: float = 0.0
    sparse_score: float = 0.0
    fused_score: float = 0.0
    rerank_score: float = 0.0

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id

    @property
    def filename(self) -> str:
        return self.chunk.filename

    @property
    def page_number(self) -> int:
        return self.chunk.page_number

    @property
    def text(self) -> str:
        return self.chunk.text
