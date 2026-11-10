"""
backend/services/reranker.py
Cross-Encoder Reranker using cross-encoder/ms-marco-MiniLM-L-6-v2 (CPU-only).
"""

from __future__ import annotations

import threading
from typing import List, Optional

from backend.config import get_config
from backend.models.chunk import RetrievedChunk
from backend.utils.logging import get_logger

logger = get_logger(__name__)


class CrossEncoderReranker:
    """
    Singleton cross-encoder reranker for high-precision passage scoring.
    """

    _instance: Optional["CrossEncoderReranker"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "CrossEncoderReranker":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.config = get_config()
        self.model_name = getattr(
            self.config,
            "reranker_model",
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
        )
        self.device = getattr(self.config, "reranker_device", "cpu")
        self.batch_size = getattr(self.config, "reranker_batch_size", 16)

        self._model = None
        self._load_failed = False
        self._initialized = True

    def _load_model(self) -> None:
        """Lazy load the CrossEncoder model."""
        if self._model is not None or self._load_failed:
            return

        with self._lock:
            if self._model is not None or self._load_failed:
                return
            try:
                from sentence_transformers import CrossEncoder

                logger.info(
                    "Loading CrossEncoder model %s on device=%s",
                    self.model_name,
                    self.device,
                )
                self._model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                    max_length=512,
                )
                logger.info("CrossEncoder model loaded successfully")
            except Exception as exc:
                self._load_failed = True
                logger.error("Failed to load CrossEncoder model %s: %s", self.model_name, exc)

    def is_ready(self) -> bool:
        """Return True if model is loaded or capable of being loaded."""
        if self._load_failed:
            return False
        return True

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_n: int = 5,
    ) -> List[RetrievedChunk]:
        """
        Rerank a list of retrieved chunks against the query using CrossEncoder.
        """
        if not candidates or not query or not query.strip():
            return []

        self._load_model()

        if self._model is None:
            logger.warning(
                "CrossEncoder unavailable, returning top %d candidates without reranking",
                top_n,
            )
            return candidates[:top_n]

        try:
            pairs = [[query, c.text] for c in candidates]
            scores = self._model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )

            # Assign rerank scores
            for chunk, score in zip(candidates, scores):
                chunk.rerank_score = float(score)

            # Sort descending by rerank_score
            sorted_candidates = sorted(
                candidates,
                key=lambda x: x.rerank_score,
                reverse=True,
            )
            return sorted_candidates[:top_n]

        except Exception as exc:
            logger.error("Error during reranking: %s. Returning raw candidates.", exc)
            return candidates[:top_n]


def get_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker()

