"""
backend/services/embedding_service.py
Singleton EmbeddingService: tries Ollama nomic-embed-text first,
falls back to sentence-transformers all-MiniLM-L6-v2 (CPU-only).
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/embeddings"
OLLAMA_MODEL = "nomic-embed-text"
OLLAMA_TIMEOUT = 5          # seconds for the probe request
OLLAMA_EMBED_TIMEOUT = 30   # seconds for embedding calls

ST_MODEL_NAME = "all-MiniLM-L6-v2"
ST_DIMENSION = 384

OLLAMA_DIMENSION = 768


# ---------------------------------------------------------------------------
# EmbeddingService
# ---------------------------------------------------------------------------

class EmbeddingService:
    """Singleton embedding service with Ollama primary / ST fallback."""

    _instance: Optional["EmbeddingService"] = None

    def __new__(cls) -> "EmbeddingService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:  # type: ignore[has-type]
            return
        self._initialized = True

        # Lazy-loaded SentenceTransformer model
        self._st_model = None
        self._use_ollama: bool = False
        self._dimension: int = ST_DIMENSION

        # Try Ollama first
        self._use_ollama = self._probe_ollama()
        if self._use_ollama:
            self._dimension = OLLAMA_DIMENSION
            logger.info("EmbeddingService: using Ollama nomic-embed-text (dim=%d)", self._dimension)
        else:
            self._dimension = ST_DIMENSION
            logger.info(
                "EmbeddingService: Ollama unavailable, will use sentence-transformers %s (dim=%d)",
                ST_MODEL_NAME,
                self._dimension,
            )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _probe_ollama(self) -> bool:
        """Return True if Ollama is reachable and the embedding model works."""
        try:
            import httpx  # type: ignore

            resp = httpx.post(
                OLLAMA_URL,
                json={"model": OLLAMA_MODEL, "prompt": "hello"},
                timeout=OLLAMA_TIMEOUT,
            )
            if resp.status_code == 200:
                data = resp.json()
                if "embedding" in data and len(data["embedding"]) > 0:
                    return True
            logger.warning("EmbeddingService: Ollama probe returned status %d", resp.status_code)
        except Exception as exc:
            logger.debug("EmbeddingService: Ollama probe failed (%s), using ST fallback", exc)
        return False

    def _load_st_model(self) -> None:
        """Lazy-load the SentenceTransformer model (CPU only)."""
        if self._st_model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            logger.info("EmbeddingService: loading sentence-transformers model %s …", ST_MODEL_NAME)
            t0 = time.time()
            self._st_model = SentenceTransformer(ST_MODEL_NAME, device="cpu")
            logger.info(
                "EmbeddingService: ST model loaded in %.1fs", time.time() - t0
            )
        except Exception as exc:
            logger.error("EmbeddingService: failed to load ST model: %s", exc)
            raise RuntimeError(f"Cannot load sentence-transformers model: {exc}") from exc

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        """Normalize a 1-D or 2-D array to unit length (row-wise for 2-D)."""
        if vec.ndim == 1:
            norm = np.linalg.norm(vec)
            return vec / (norm + 1e-10)
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        return vec / (norms + 1e-10)

    # ------------------------------------------------------------------
    # Ollama embedding call
    # ------------------------------------------------------------------

    def _embed_via_ollama(self, text: str) -> np.ndarray:
        import httpx  # type: ignore

        resp = httpx.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": text},
            timeout=OLLAMA_EMBED_TIMEOUT,
        )
        resp.raise_for_status()
        vec = np.array(resp.json()["embedding"], dtype=np.float32)
        return self._normalize(vec)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_text(self, text: str) -> np.ndarray:
        """Embed a single text string → 1-D float32 numpy array (normalized)."""
        if self._use_ollama:
            try:
                return self._embed_via_ollama(text)
            except Exception as exc:
                logger.warning(
                    "EmbeddingService: Ollama call failed (%s), falling back to ST", exc
                )
                self._use_ollama = False
                self._dimension = ST_DIMENSION

        # Sentence-transformers path
        self._load_st_model()
        vec = self._st_model.encode(text, normalize_embeddings=True, device="cpu")  # type: ignore
        return np.array(vec, dtype=np.float32)

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed a list of texts → 2-D float32 numpy array of shape (N, dim),
        rows normalized to unit length.
        """
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)

        if self._use_ollama:
            try:
                rows = [self._embed_via_ollama(t) for t in texts]
                return np.stack(rows, axis=0).astype(np.float32)
            except Exception as exc:
                logger.warning(
                    "EmbeddingService: Ollama batch call failed (%s), falling back to ST", exc
                )
                self._use_ollama = False
                self._dimension = ST_DIMENSION

        # Sentence-transformers batched
        self._load_st_model()
        vectors = self._st_model.encode(  # type: ignore
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            device="cpu",
            show_progress_bar=False,
        )
        return np.array(vectors, dtype=np.float32)

    def get_embedding_dimension(self) -> int:
        """Return the embedding dimension for the currently-active backend."""
        return self._dimension

    def is_ready(self) -> bool:
        """
        Return True if the service can produce embeddings.
        (For ST: always True as long as the library is installed;
         lazy-load happens on first use.)
        """
        try:
            from sentence_transformers import SentenceTransformer  # noqa: F401

            return True
        except ImportError:
            return self._use_ollama


# Convenience singleton accessor
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
