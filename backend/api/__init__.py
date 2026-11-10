"""API package for EnterpriseIQ backend."""

from backend.api.chat import router as chat_router
from backend.api.documents import router as documents_router
from backend.api.health import router as health_router
from backend.api.upload import router as upload_router

__all__ = [
    "chat_router",
    "documents_router",
    "health_router",
    "upload_router",
]
