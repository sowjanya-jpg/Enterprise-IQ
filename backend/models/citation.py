from dataclasses import dataclass
from pydantic import BaseModel


@dataclass
class Citation:
    filename: str
    page_number: int
    quote: str
    relevance_score: float
    doc_id: str


class CitationResponse(BaseModel):
    filename: str
    page_number: int
    quote: str
    relevance_score: float
