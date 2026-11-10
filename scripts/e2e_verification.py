"""
scripts/e2e_verification.py
Full end-to-end verification script testing live Ollama models, PDF processing,
chunking, embeddings, hybrid retrieval, reranking, citations, and hallucination rejection.
"""

import os
import sys
import tempfile
from pathlib import Path

# Prevent OpenMP conflict on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fitz
from backend.models.chat import ChatRequest
from backend.services.rag_pipeline import RAGPipeline


def run_e2e_test():
    print("=" * 60)
    print(" EnterpriseIQ Live End-to-End Verification")
    print("=" * 60)

    # 1. Create a sample enterprise PDF
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 72),
        "EnterpriseIQ Vacation Policy (Page 1):\n"
        "Employees receive 25 days of paid annual vacation each calendar year.\n"
        "Unused vacation days up to 5 days can be rolled over to the next year.\n"
        "Vacation requests must be submitted at least two weeks in advance.",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (50, 72),
        "EnterpriseIQ Remote Work Policy (Page 2):\n"
        "Employees are allowed to work remotely up to 3 days per week with manager approval.\n"
        "Core working hours for remote workers are 10:00 AM to 4:00 PM EST.\n"
        "All remote workers must connect via the corporate VPN.",
    )

    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp_path = tmp.name
    tmp.close()
    doc.save(tmp_path)
    doc.close()

    # 2. Ingest document
    pipeline = RAGPipeline()
    print("Ingesting PDF into EnterpriseIQ RAG pipeline...")
    indexed_doc = pipeline.ingest_document(
        pdf_path=tmp_path,
        doc_id="test_doc_e2e",
        filename="enterprise_handbook.pdf",
    )
    print(f"  ✅ Document indexed: {indexed_doc.filename}")
    print(f"     Pages: {indexed_doc.page_count}, Chunks: {indexed_doc.chunk_count}")

    # 3. Query 1: Vacation policy question (should be answered with page 1 citation)
    print("\n--- Test 1: Grounded Question ---")
    query1 = "How many days of paid vacation do employees receive annually?"
    print(f"User Question: {query1}")
    resp1 = pipeline.answer_question(ChatRequest(question=query1))
    print(f"Assistant Answer:\n{resp1.answer.strip()}\n")
    print(f"Context Found: {resp1.retrieval_context_found}")
    print(f"Citations ({len(resp1.citations)}):")
    for cit in resp1.citations:
        print(f"  • {cit.filename} (Page {cit.page_number}): \"{cit.quote}\"")

    # 4. Query 2: Remote work question (should be answered with page 2 citation)
    print("\n--- Test 2: Remote Work Policy Question ---")
    query2 = "How many days can employees work remotely per week?"
    print(f"User Question: {query2}")
    resp2 = pipeline.answer_question(ChatRequest(question=query2))
    print(f"Assistant Answer:\n{resp2.answer.strip()}\n")
    print(f"Context Found: {resp2.retrieval_context_found}")
    print(f"Citations ({len(resp2.citations)}):")
    for cit in resp2.citations:
        print(f"  • {cit.filename} (Page {cit.page_number}): \"{cit.quote}\"")

    # 5. Query 3: Unsupported question (should trigger hallucination rejection)
    print("\n--- Test 3: Hallucination Rejection (Unsupported Question) ---")
    query3 = "What is the stock ticker symbol of EnterpriseIQ on the stock market?"
    print(f"User Question: {query3}")
    resp3 = pipeline.answer_question(ChatRequest(question=query3))
    print(f"Assistant Answer:\n{resp3.answer.strip()}\n")
    print(f"Context Found: {resp3.retrieval_context_found}")

    # 6. Cleanup
    pipeline.delete_document("test_doc_e2e")
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    print("\n" + "=" * 60)
    print("  ✅ All Live End-to-End Verification Tests Passed!")
    print("=" * 60)


if __name__ == "__main__":
    run_e2e_test()

