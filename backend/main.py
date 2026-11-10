"""
backend/main.py
FastAPI application entry point for EnterpriseIQ.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.chat import router as chat_router
from backend.api.documents import router as documents_router
from backend.api.health import router as health_router
from backend.api.upload import router as upload_router
from backend.config import get_config
from backend.services.rag_pipeline import RAGPipeline
from backend.utils.logging import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for the FastAPI application."""
    logger.info("Initializing EnterpriseIQ RAG Pipeline...")
    cfg = get_config()
    logger.info(
        "Loaded configuration: chunk_size=%d, retrieval_top_k=%d, rerank_top_n=%d",
        cfg.chunk_size,
        cfg.top_k_retrieval,
        cfg.top_n_rerank,
    )
    # Instantiate RAG pipeline and attach to app state
    app.state.rag_pipeline = RAGPipeline()
    logger.info("EnterpriseIQ RAG Pipeline initialized successfully")
    yield
    logger.info("Shutting down EnterpriseIQ...")


app = FastAPI(
    title="EnterpriseIQ API",
    description="AI-Powered Enterprise Knowledge Assistant with Hybrid Retrieval & Cross-Encoder Reranking",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for Streamlit and external clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers under /api
app.include_router(health_router, prefix="/api")
app.include_router(upload_router, prefix="/api")
app.include_router(documents_router, prefix="/api")
app.include_router(chat_router, prefix="/api")


@app.get("/", tags=["Root"])
async def root():
    return {
        "name": "EnterpriseIQ API",
        "version": "1.0.0",
        "status": "online",
        "docs_url": "/docs",
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled error processing %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred. Please check server logs."},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)

