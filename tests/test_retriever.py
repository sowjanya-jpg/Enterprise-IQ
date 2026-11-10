"""
tests/test_retriever.py
Tests for HybridVectorStore, HybridRetriever, and CrossEncoderReranker.
"""

import tempfile
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from backend.models.chunk import Chunk, RetrievedChunk
from backend.services.hybrid_retriever import HybridRetriever
from backend.services.reranker import CrossEncoderReranker
from backend.services.vector_store import HybridVectorStore


class MockEmbeddingService:
    def __init__(self, dim=64):
        self.dim = dim

    def embed_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if "security" in text.lower():
            vec[0] = 1.0
        elif "lunch" in text.lower():
            vec[1] = 1.0
        else:
            vec[2] = 1.0
        return vec / np.linalg.norm(vec)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed_text(t) for t in texts], axis=0)

    def is_ready(self) -> bool:
        return True


def test_add_and_search_dense_and_sparse():
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = HybridVectorStore(persistence_dir=tmp_dir)
        mock_emb = MockEmbeddingService(dim=64)

        chunks = [
            Chunk(chunk_id="c1", doc_id="d1", filename="hr.pdf", page_number=1, text="Employees get 20 days vacation."),
            Chunk(chunk_id="c2", doc_id="d1", filename="hr.pdf", page_number=2, text="Health insurance covers dental."),
            Chunk(chunk_id="c3", doc_id="d2", filename="tech.pdf", page_number=1, text="Deployments use Kubernetes clusters."),
        ]
        embeddings = mock_emb.embed_texts([c.text for c in chunks])
        store.add_document(chunks, embeddings)

        assert len(store) == 3

        # Test BM25 sparse search
        sparse_res = store.search_sparse("vacation days", top_k=2)
        assert len(sparse_res) > 0
        assert sparse_res[0][0].chunk_id == "c1"

        # Test FAISS dense search
        q_emb = mock_emb.embed_text("vacation days")
        dense_res = store.search_dense(q_emb, top_k=2)
        assert len(dense_res) == 2


def test_delete_document_removes_chunks():
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = HybridVectorStore(persistence_dir=tmp_dir)
        mock_emb = MockEmbeddingService(dim=64)

        chunks_d1 = [Chunk(chunk_id="c1", doc_id="d1", filename="f1.pdf", page_number=1, text="Text one")]
        chunks_d2 = [Chunk(chunk_id="c2", doc_id="d2", filename="f2.pdf", page_number=1, text="Text two")]

        store.add_document(chunks_d1, mock_emb.embed_texts(["Text one"]))
        store.add_document(chunks_d2, mock_emb.embed_texts(["Text two"]))
        assert len(store) == 2

        # Delete d1
        deleted = store.delete_document("d1")
        assert deleted is True
        assert len(store) == 1
        assert store.chunks[0].doc_id == "d2"

        # Search should not return c1
        sparse_res = store.search_sparse("Text one", top_k=5)
        chunk_ids = [c.chunk_id for c, _ in sparse_res]
        assert "c1" not in chunk_ids


def test_rrf_hybrid_retrieval():
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = HybridVectorStore(persistence_dir=tmp_dir)
        mock_emb = MockEmbeddingService(dim=64)
        retriever = HybridRetriever(vector_store=store, embedding_service=mock_emb)

        chunks = [
            Chunk(chunk_id="c1", doc_id="d1", filename="f.pdf", page_number=1, text="Security clearance requirements."),
            Chunk(chunk_id="c2", doc_id="d1", filename="f.pdf", page_number=2, text="Lunch policy and cafeteria hours."),
        ]
        store.add_document(chunks, mock_emb.embed_texts([c.text for c in chunks]))

        results = retriever.retrieve("security clearance", top_k=2)
        assert len(results) > 0
        assert isinstance(results[0], RetrievedChunk)
        assert results[0].chunk.chunk_id == "c1"
        assert results[0].fused_score > 0.0


def test_cross_encoder_reranker():
    reranker = CrossEncoderReranker()
    # Mock the internal model to avoid network download in unit test
    mock_model = MagicMock()
    mock_model.predict.return_value = [0.95, 0.20]
    reranker._model = mock_model

    c1 = Chunk(chunk_id="c1", doc_id="d1", filename="f.pdf", page_number=1, text="Direct answer text.")
    c2 = Chunk(chunk_id="c2", doc_id="d1", filename="f.pdf", page_number=2, text="Unrelated text.")
    rc1 = RetrievedChunk(chunk=c1, fused_score=0.5)
    rc2 = RetrievedChunk(chunk=c2, fused_score=0.4)

    ranked = reranker.rerank("question", [rc1, rc2], top_n=2)
    assert len(ranked) == 2
    # rc1 should be ranked first because score is 0.95
    assert ranked[0].chunk_id == "c1"
    assert ranked[0].rerank_score == 0.95
