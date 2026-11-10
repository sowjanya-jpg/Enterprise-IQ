"""
backend/services/vector_store.py
Hybrid vector and keyword store:
- Dense index: FAISS (IndexFlatIP for cosine similarity with L2-normalized embeddings)
- Sparse index: BM25 (rank_bm25.BM25Okapi)
- Persistence: saves/loads FAISS index, BM25 corpus, and chunk metadata to disk
- Thread-safe updates: supports dynamic document add, delete (with index rebuild), and filtering
"""

from __future__ import annotations

import os
import pickle
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from backend.config import get_config
from backend.models.chunk import Chunk
from backend.utils.logging import get_logger

logger = get_logger(__name__)


def _tokenize(text: str) -> List[str]:
    """Simple alphanumeric tokenizer for BM25 matching."""
    import re
    return [t.lower() for t in re.findall(r"\w+", text) if len(t) > 1]


class HybridVectorStore:
    """
    Hybrid store combining FAISS dense vector search and BM25 sparse keyword search.
    """

    def __init__(self, persistence_dir: Optional[str] = None) -> None:
        cfg = get_config()
        self.persistence_dir = Path(persistence_dir or cfg.vector_store_dir)
        self.persistence_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self.faiss_index: Optional[faiss.IndexFlatIP] = None
        self.bm25_index: Optional[BM25Okapi] = None
        self.chunks: List[Chunk] = []
        self.chunk_ids: List[str] = []
        self.doc_id_to_chunk_ids: Dict[str, List[str]] = {}
        self.embedding_dim: Optional[int] = None

        # Attempt to load persisted store if present
        self.load()

    def __len__(self) -> int:
        return len(self.chunks)

    # ----------------------------------------------------------------------
    # Adding and Deleting Documents
    # ----------------------------------------------------------------------

    def add_document(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        """
        Add chunks and their pre-computed embeddings for a document.
        Embeddings must be a 2D float32 array normalized to unit length.
        """
        if not chunks:
            logger.warning("add_document called with empty chunks list")
            return

        with self._lock:
            embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
            if embeddings.ndim != 2 or len(embeddings) != len(chunks):
                raise ValueError(
                    f"Embeddings shape {embeddings.shape} does not match chunks length {len(chunks)}"
                )

            dim = embeddings.shape[1]
            if self.faiss_index is None:
                self.embedding_dim = dim
                self.faiss_index = faiss.IndexFlatIP(dim)
            elif self.embedding_dim != dim:
                raise ValueError(
                    f"Dimension mismatch: store dimension is {self.embedding_dim}, got {dim}"
                )

            # Ensure normalized vectors for inner-product to equal cosine similarity
            faiss.normalize_L2(embeddings)

            # Update FAISS
            self.faiss_index.add(embeddings)

            # Update in-memory chunk registry
            for c in chunks:
                self.chunks.append(c)
                self.chunk_ids.append(c.chunk_id)
                self.doc_id_to_chunk_ids.setdefault(c.doc_id, []).append(c.chunk_id)

            # Rebuild BM25 index over all active chunks
            corpus = [_tokenize(c.text) for c in self.chunks]
            # Avoid BM25 failure on completely empty corpus
            if corpus and any(len(doc) > 0 for doc in corpus):
                self.bm25_index = BM25Okapi(corpus)
            else:
                self.bm25_index = None

            # Persist automatically
            self.save()
            logger.info(
                "Added %d chunks for document %s (total chunks: %d)",
                len(chunks),
                chunks[0].doc_id,
                len(self.chunks),
            )

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks associated with doc_id and rebuild the indices.
        Returns True if the document was found and removed, False otherwise.
        """
        with self._lock:
            if doc_id not in self.doc_id_to_chunk_ids:
                logger.warning("Document %s not found in vector store", doc_id)
                return False

            removed_ids = set(self.doc_id_to_chunk_ids.pop(doc_id))
            remaining_chunks = [c for c in self.chunks if c.chunk_id not in removed_ids]

            self.chunks = remaining_chunks
            self.chunk_ids = [c.chunk_id for c in remaining_chunks]

            # Rebuild FAISS index
            if self.chunks and any(c.embedding is not None for c in self.chunks):
                valid_embs = [c.embedding for c in self.chunks if c.embedding is not None]
                if len(valid_embs) == len(self.chunks):
                    mat = np.stack(valid_embs, axis=0).astype(np.float32)
                    faiss.normalize_L2(mat)
                    self.faiss_index = faiss.IndexFlatIP(self.embedding_dim)
                    self.faiss_index.add(mat)
                else:
                    # In case embeddings weren't saved per chunk, reset index to match size
                    self.faiss_index = None
            elif not self.chunks:
                self.faiss_index = None if self.embedding_dim is None else faiss.IndexFlatIP(self.embedding_dim)
            else:
                self.faiss_index = None

            # Rebuild BM25
            if self.chunks:
                corpus = [_tokenize(c.text) for c in self.chunks]
                self.bm25_index = BM25Okapi(corpus) if corpus else None
            else:
                self.bm25_index = None

            self.save()
            logger.info("Deleted document %s (remaining chunks: %d)", doc_id, len(self.chunks))
            return True

    # ----------------------------------------------------------------------
    # Retrieval Methods
    # ----------------------------------------------------------------------

    def search_dense(
        self,
        query_embedding: np.ndarray,
        top_k: int = 20,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Tuple[Chunk, float]]:
        """
        Search FAISS index using cosine similarity.
        Returns a list of (Chunk, score) pairs sorted in descending order of score.
        """
        if self.faiss_index is None or len(self.chunks) == 0:
            return []

        q_emb = np.ascontiguousarray(query_embedding, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(q_emb)

        # Retrieve more candidates if filtering by doc_ids
        search_k = min(len(self.chunks), top_k * 4 if doc_ids else top_k)
        scores, indices = self.faiss_index.search(q_emb, search_k)

        results: List[Tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            if doc_ids is not None and chunk.doc_id not in doc_ids:
                continue
            results.append((chunk, float(score)))
            if len(results) >= top_k:
                break

        return results

    def search_sparse(
        self,
        query: str,
        top_k: int = 20,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Tuple[Chunk, float]]:
        """
        Search BM25 index using tokenized query.
        Returns a list of (Chunk, score) pairs sorted in descending order of score.
        """
        if self.bm25_index is None or len(self.chunks) == 0:
            return []

        tokens = _tokenize(query)
        if not tokens:
            return []

        scores = self.bm25_index.get_scores(tokens)
        ranked_indices = np.argsort(scores)[::-1]

        results: List[Tuple[Chunk, float]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            chunk = self.chunks[idx]
            if doc_ids is not None and chunk.doc_id not in doc_ids:
                continue
            results.append((chunk, score))
            if len(results) >= top_k:
                break

        return results

    # ----------------------------------------------------------------------
    # Persistence
    # ----------------------------------------------------------------------

    def save(self, directory: Optional[str] = None) -> None:
        """Save FAISS index and chunk metadata to disk."""
        save_dir = Path(directory or self.persistence_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        faiss_path = save_dir / "faiss_index.bin"
        metadata_path = save_dir / "metadata.pkl"

        if self.faiss_index is not None:
            faiss.write_index(self.faiss_index, str(faiss_path))

        payload = {
            "chunks": self.chunks,
            "chunk_ids": self.chunk_ids,
            "doc_id_to_chunk_ids": self.doc_id_to_chunk_ids,
            "embedding_dim": self.embedding_dim,
        }
        with open(metadata_path, "wb") as f:
            pickle.dump(payload, f)

        logger.debug("Vector store saved to %s", save_dir)

    def load(self, directory: Optional[str] = None) -> bool:
        """Load FAISS index and chunk metadata from disk if available."""
        load_dir = Path(directory or self.persistence_dir)
        faiss_path = load_dir / "faiss_index.bin"
        metadata_path = load_dir / "metadata.pkl"

        if not metadata_path.exists():
            return False

        try:
            with open(metadata_path, "rb") as f:
                data = pickle.load(f)

            self.chunks = data.get("chunks", [])
            self.chunk_ids = data.get("chunk_ids", [])
            self.doc_id_to_chunk_ids = data.get("doc_id_to_chunk_ids", {})
            self.embedding_dim = data.get("embedding_dim", None)

            if faiss_path.exists():
                self.faiss_index = faiss.read_index(str(faiss_path))
            else:
                self.faiss_index = None

            # Rebuild BM25 in memory
            if self.chunks:
                corpus = [_tokenize(c.text) for c in self.chunks]
                self.bm25_index = BM25Okapi(corpus) if corpus else None

            logger.info("Loaded vector store from %s with %d chunks", load_dir, len(self.chunks))
            return True
        except Exception as exc:
            logger.error("Failed to load vector store from %s: %s", load_dir, exc)
            return False

    def get_all_doc_ids(self) -> List[str]:
        return list(self.doc_id_to_chunk_ids.keys())

    def get_chunk_count(self) -> int:
        return len(self.chunks)

