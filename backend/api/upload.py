"""
backend/api/upload.py
Document upload and indexing endpoints.
"""

import os
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from pydantic import BaseModel

from backend.config import get_config
from backend.models.document import DocumentResponse
from backend.services.pdf_processor import PDFExtractionError
from backend.utils.helpers import generate_uuid, sanitize_filename
from backend.utils.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["Documents"])


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    page_count: int
    chunk_count: int
    file_size_mb: float
    message: str


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(request: Request, file: UploadFile = File(...)):
    """
    Upload and index a PDF document:
    1. Validates that the file is a PDF
    2. Validates file size
    3. Saves PDF to data/uploads
    4. Extracts, chunks, embeds, and indexes into FAISS + BM25
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required",
        )

    # Validate extension
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Only PDF files are supported. Received: {file.filename}",
        )

    cfg = get_config()
    upload_dir = Path(cfg.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    sanitized_name = sanitize_filename(file.filename)
    dest_path = upload_dir / sanitized_name

    # Read and check file size
    content = await file.read()
    max_bytes = cfg.max_file_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {cfg.max_file_size_mb} MB",
        )

    with open(dest_path, "wb") as f:
        f.write(content)

    doc_id = generate_uuid()
    rag_pipeline = request.app.state.rag_pipeline

    try:
        doc = rag_pipeline.ingest_document(
            pdf_path=str(dest_path),
            doc_id=doc_id,
            filename=sanitized_name,
        )
        file_size_mb = round(len(content) / (1024 * 1024), 2)

        return UploadResponse(
            doc_id=doc.doc_id,
            filename=doc.filename,
            page_count=doc.page_count,
            chunk_count=doc.chunk_count,
            file_size_mb=file_size_mb,
            message="Document successfully uploaded, processed, and indexed",
        )
    except PDFExtractionError as exc:
        if dest_path.exists():
            dest_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"PDF extraction error: {exc}",
        )
    except Exception as exc:
        logger.error("Failed to ingest document %s: %s", sanitized_name, exc, exc_info=True)
        if dest_path.exists():
            dest_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document indexing failed: {exc}",
        )

