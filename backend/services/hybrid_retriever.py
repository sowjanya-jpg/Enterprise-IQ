"""
backend/services/hybrid_retriever.py
Hybrid Retriever: Dense Search (FAISS) + Sparse Search (BM25) with Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from backend.config import get_config
from backend.models.chunk import Chunk, RetrievedChunk
from backend.services.embedding_service import EmbeddingService, get_embedding_service
from backend.services.vector_store import HybridVectorStore
from backend.utils.logging import get_logger

logger = get_logger(__name__)


class HybridRetriever:
    """
    Retrieves candidates using both dense (FAISS) and sparse (BM25) search,
    combining them with Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        vector_store: Optional[HybridVectorStore] = None,
        embedding_service: Optional[EmbeddingService] = None,
    ) -> None:
        self.config = get_config()
        self.vector_store = vector_store if vector_store is not None else HybridVectorStore()
        self.embedding_service = embedding_service if embedding_service is not None else get_embedding_service()

        self.dense_weight = getattr(self.config, "dense_weight", 0.6)
        self.sparse_weight = getattr(self.config, "sparse_weight", 0.4)
        self.rrf_k = getattr(self.config, "rrf_k", 60)

    def retrieve(
        self,
        query: str,
        top_k: int = 20,
        doc_ids: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """
        Execute hybrid search and merge using Reciprocal Rank Fusion.
        """
        if not query or not query.strip():
            return []

        # 1. Dense search
        dense_results: List[Tuple[Chunk, float]] = []
        try:
            q_emb = self.embedding_service.embed_text(query)
            dense_results = self.vector_store.search_dense(
                query_embedding=q_emb,
                top_k=top_k * 2,
                doc_ids=doc_ids,
            )
        except Exception as exc:
            logger.error("Dense search failed: %s", exc)

        # 2. Sparse search
        sparse_results: List[Tuple[Chunk, float]] = []
        try:
            sparse_results = self.vector_store.search_sparse(
                query=query,
                top_k=top_k * 2,
                doc_ids=doc_ids,
            )
        except Exception as exc:
            logger.error("Sparse search failed: %s", exc)

        # 3. Reciprocal Rank Fusion
        # Mapping from chunk_id -> dict of tracking info
        candidates: Dict[str, Dict] = {}

        # Process dense ranks
        for rank, (chunk, score) in enumerate(dense_results, start=1):
            cid = chunk.chunk_id
            if cid not in candidates:
                candidates[cid] = {
                    "chunk": chunk,
                    "dense_score": score,
                    "sparse_score": 0.0,
                    "fused_score": 0.0,
                }
            candidates[cid]["dense_score"] = score
            candidates[cid]["fused_score"] += self.dense_weight / (self.rrf_k + rank)

        # Process sparse ranks
        for rank, (chunk, score) in enumerate(sparse_results, start=1):
            cid = chunk.chunk_id
            if cid not in candidates:
                candidates[cid] = {
                    "chunk": chunk,
                    "dense_score": 0.0,
                    "sparse_score": score,
                    "fused_score": 0.0,
                }
            candidates[cid]["sparse_score"] = score
            candidates[cid]["fused_score"] += self.sparse_weight / (self.rrf_k + rank)

        # 4. Sort by fused score descending
        sorted_candidates = sorted(
            candidates.values(),
            key=lambda x: x["fused_score"],
            reverse=True,
        )

        # 5. Build RetrievedChunk objects
        retrieved: List[RetrievedChunk] = []
        for item in sorted_candidates[:top_k]:
            retrieved.append(
                RetrievedChunk(
                    chunk=item["chunk"],
                    dense_score=item["dense_score"],
                    sparse_score=item["sparse_score"],
                    fused_score=item["fused_score"],
                    rerank_score=item["fused_score"],  # Initialized to fused score
                )
            )

        logger.debug(
            "Hybrid retrieval returned %d candidates for query: %s",
            len(retrieved),
            query[:50],
        )
        return retrieved

