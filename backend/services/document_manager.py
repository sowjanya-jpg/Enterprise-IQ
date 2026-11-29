"""
Document registry manager – persists document metadata to disk as JSON.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Lazy import helpers
# ---------------------------------------------------------------------------

def _get_document_cls():
    from backend.models.document import Document  # type: ignore
    return Document


REGISTRY_PATH = os.path.join(
    os.path.dirname(__file__),
    "..", "..", "data", "metadata", "documents.json",
)


def _resolve_registry_path() -> str:
    """Return an absolute, normalised path to the registry file."""
    base = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "metadata")
    )
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "documents.json")


class DocumentManager:
    """Thread-safe document registry with JSON persistence (singleton)."""

    _instance: Optional["DocumentManager"] = None
    _class_lock: threading.Lock = threading.Lock()

    # ------------------------------------------------------------------
    # Singleton
    # ------------------------------------------------------------------

    def __new__(cls, registry_path: Optional[str] = None) -> "DocumentManager":
        with cls._class_lock:
            if registry_path is not None:
                instance = super().__new__(cls)
                instance._lock = threading.Lock()
                instance._registry_path = registry_path
                instance._store = {}
                instance._load()
                return instance
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._lock = threading.Lock()
                instance._registry_path = _resolve_registry_path()
                instance._store = {}
                instance._load()
                cls._instance = instance
        return cls._instance

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Load registry from disk (call with _lock held or during init)."""
        path = self._registry_path
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                    if isinstance(data, dict):
                        self._store = data
            except (json.JSONDecodeError, OSError):
                self._store = {}

    def _save(self) -> None:
        """Persist registry to disk (must be called with _lock held)."""
        path = self._registry_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self._store, fh, indent=2, default=str)

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _doc_to_dict(doc) -> dict:
        """Convert a Document dataclass to a JSON-serialisable dict."""
        return {
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "upload_time": doc.upload_time.isoformat()
            if isinstance(doc.upload_time, datetime)
            else str(doc.upload_time),
            "page_count": doc.page_count,
            "chunk_count": doc.chunk_count,
            "file_size_bytes": doc.file_size_bytes,
            "status": doc.status,
            "error_message": getattr(doc, "error_message", None),
        }

    @staticmethod
    def _dict_to_doc(data: dict):
        """Reconstruct a Document from a dict."""
        Document = _get_document_cls()
        upload_time = data.get("upload_time")
        if isinstance(upload_time, str):
            try:
                upload_time = datetime.fromisoformat(upload_time)
            except ValueError:
                upload_time = datetime.now(timezone.utc)
        return Document(
            doc_id=data["doc_id"],
            filename=data["filename"],
            upload_time=upload_time or datetime.now(timezone.utc),
            page_count=data.get("page_count", 0),
            chunk_count=data.get("chunk_count", 0),
            file_size_bytes=data.get("file_size_bytes", 0),
            status=data.get("status", "unknown"),
            error_message=data.get("error_message"),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register_document(self, doc) -> None:
        """Add or replace a document in the registry."""
        with self._lock:
            self._store[doc.doc_id] = self._doc_to_dict(doc)
            self._save()

    def get_document(self, doc_id: str) -> Optional[object]:
        """Return a Document by ID, or None."""
        with self._lock:
            data = self._store.get(doc_id)
            if data is None:
                return None
            return self._dict_to_doc(data)

    def list_documents(self) -> list:
        """Return all registered Document objects."""
        with self._lock:
            return [self._dict_to_doc(d) for d in self._store.values()]

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document from the registry. Returns True if removed."""
        with self._lock:
            if doc_id not in self._store:
                return False
            del self._store[doc_id]
            self._save()
            return True

    def update_status(
        self,
        doc_id: str,
        status: str,
        error_msg: Optional[str] = None,
    ) -> None:
        """Update the status (and optional error message) of a document."""
        with self._lock:
            if doc_id in self._store:
                self._store[doc_id]["status"] = status
                if error_msg is not None:
                    self._store[doc_id]["error_message"] = error_msg
                self._save()

    def document_exists(self, filename: str) -> Optional[str]:
        """Return the doc_id of a document with the given filename, or None."""
        with self._lock:
            for doc_id, data in self._store.items():
                if data.get("filename") == filename:
                    return doc_id
            return None


def get_document_manager() -> DocumentManager:
    return DocumentManager()
