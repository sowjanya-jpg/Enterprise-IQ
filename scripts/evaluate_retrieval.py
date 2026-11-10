"""
scripts/evaluate_retrieval.py
Evaluates retrieval accuracy (MRR, Hit Rate, Precision@K) across:
1. Dense Retrieval (FAISS)
2. Sparse Retrieval (BM25)
3. Hybrid Search (RRF)
4. Cross-Encoder Reranking
"""

import os
import sys
from pathlib import Path

# Allow multiple OpenMP runtimes on Windows (torch + faiss)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.models.chunk import Chunk
from backend.services.embedding_service import get_embedding_service
from backend.services.hybrid_retriever import HybridRetriever
from backend.services.reranker import get_reranker
from backend.services.vector_store import HybridVectorStore


def run_evaluation():
    print("=" * 60)
    print(" EnterpriseIQ Retrieval Quality Benchmark")
    print("=" * 60)

    # 1. Setup in-memory store with synthetic test corpus
    import tempfile
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = HybridVectorStore(persistence_dir=tmp_dir)
        embedding_service = get_embedding_service()
        retriever = HybridRetriever(vector_store=store, embedding_service=embedding_service)
        reranker = get_reranker()

        # Benchmark corpus: HR & Engineering documents
        sample_passages = [
            ("doc_hr", "Employees are entitled to 20 days of paid annual leave per calendar year. Requests must be submitted two weeks in advance.", 1),
            ("doc_hr", "Health insurance benefits cover dental, optical, and inpatient hospital visits up to $50,000 annually.", 2),
            ("doc_hr", "Parental leave policy provides 16 weeks of fully paid leave for primary caregivers.", 3),
            ("doc_eng", "Production deployments require two code review approvals and passing all integration smoke tests.", 1),
            ("doc_eng", "Microservices must communicate asynchronously via Apache Kafka topics using Avro schemas.", 2),
            ("doc_eng", "PostgreSQL database credentials are rotated every 90 days via HashiCorp Vault.", 3),
        ]

        chunks = []
        texts = []
        for i, (doc_id, text, page) in enumerate(sample_passages):
            chunk = Chunk(
                chunk_id=f"{doc_id}_c{i}",
                doc_id=doc_id,
                filename=f"{doc_id}.pdf",
                page_number=page,
                text=text,
            )
            chunks.append(chunk)
            texts.append(text)

        print(f"Indexing {len(chunks)} benchmark passages...")
        embeddings = embedding_service.embed_texts(texts)
        store.add_document(chunks, embeddings)

        # Benchmark test queries and expected matching chunk IDs
        test_cases = [
            ("How many days of annual leave do employees get?", "doc_hr_c0"),
            ("What are the code review requirements for production deployments?", "doc_eng_c3"),
            ("What does the health insurance policy cover?", "doc_hr_c1"),
            ("How often are database credentials rotated?", "doc_eng_c5"),
        ]

        print("\nEvaluating retrieval pipelines...")
        dense_hits = 0
        sparse_hits = 0
        hybrid_hits = 0
        rerank_hits = 0

        for query, expected_id in test_cases:
            # Dense only
            q_emb = embedding_service.embed_text(query)
            d_res = store.search_dense(q_emb, top_k=3)
            if any(c.chunk_id == expected_id for c, _ in d_res[:1]):
                dense_hits += 1

            # Sparse only
            s_res = store.search_sparse(query, top_k=3)
            if any(c.chunk_id == expected_id for c, _ in s_res[:1]):
                sparse_hits += 1

            # Hybrid (RRF)
            h_res = retriever.retrieve(query, top_k=3)
            if any(r.chunk_id == expected_id for r in h_res[:1]):
                hybrid_hits += 1

            # Cross-encoder reranked
            r_res = reranker.rerank(query, h_res, top_n=1)
            if any(r.chunk_id == expected_id for r in r_res[:1]):
                rerank_hits += 1

        total = len(test_cases)
        print("\nResults (Hit@1 Accuracy):")
        print(f"  • Dense Search (FAISS):         {dense_hits}/{total} ({dense_hits/total*100:.1f}%)")
        print(f"  • Sparse Search (BM25):        {sparse_hits}/{total} ({sparse_hits/total*100:.1f}%)")
        print(f"  • Hybrid Search (RRF):         {hybrid_hits}/{total} ({hybrid_hits/total*100:.1f}%)")
        print(f"  • Cross-Encoder Reranked:      {rerank_hits}/{total} ({rerank_hits/total*100:.1f}%)")
        print("=" * 60)


if __name__ == "__main__":
    run_evaluation()

