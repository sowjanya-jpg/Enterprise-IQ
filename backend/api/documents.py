"""
backend/api/documents.py
Document registry management endpoints.
"""

from fastapi import APIRouter, HTTPException, Request, status

from backend.models.document import DocumentListResponse, DocumentResponse
from backend.utils.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["Documents"])


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(request: Request):
    """List all registered and indexed documents."""
    rag_pipeline = request.app.state.rag_pipeline
    docs = rag_pipeline.list_documents()

    items = []
    total_chunks = 0
    for d in docs:
        total_chunks += d.chunk_count
        items.append(
            DocumentResponse(
                doc_id=d.doc_id,
                filename=d.filename,
                upload_time=d.upload_time.isoformat() if hasattr(d.upload_time, "isoformat") else str(d.upload_time),
                page_count=d.page_count,
                chunk_count=d.chunk_count,
                file_size_mb=round(d.file_size_bytes / (1024 * 1024), 2),
                status=d.status,
            )
        )

    return DocumentListResponse(
        documents=items,
        total_count=len(items),
        total_chunks=total_chunks,
    )


@router.get("/documents/{doc_id}", response_model=DocumentResponse)
async def get_document(doc_id: str, request: Request):
    """Retrieve metadata for a single document."""
    rag_pipeline = request.app.state.rag_pipeline
    doc = rag_pipeline.document_manager.get_document(doc_id)
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID {doc_id} not found",
        )

    return DocumentResponse(
        doc_id=doc.doc_id,
        filename=doc.filename,
        upload_time=doc.upload_time.isoformat() if hasattr(doc.upload_time, "isoformat") else str(doc.upload_time),
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        file_size_mb=round(doc.file_size_bytes / (1024 * 1024), 2),
        status=doc.status,
    )


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str, request: Request):
    """Delete a document from vector store, registry, and uploads folder."""
    rag_pipeline = request.app.state.rag_pipeline
    doc = rag_pipeline.document_manager.get_document(doc_id)
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID {doc_id} not found",
        )

    success = rag_pipeline.delete_document(doc_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete document from index",
        )

    return {
        "status": "success",
        "message": f"Document {doc.filename} ({doc_id}) successfully deleted",
        "doc_id": doc_id,
    }

