"""
tests/test_chunker.py
Unit tests for TextChunker.
"""

from backend.services.chunker import TextChunker


def test_basic_chunking_short_text():
    chunker = TextChunker(chunk_size=500, chunk_overlap=50)
    pages = [
        {"page_number": 1, "text": "Short page text that fits in one single chunk.", "char_count": 45}
    ]
    chunks = chunker.chunk_document(pages, doc_id="doc_123", filename="handbook.pdf")

    assert len(chunks) == 1
    assert chunks[0].doc_id == "doc_123"
    assert chunks[0].filename == "handbook.pdf"
    assert chunks[0].page_number == 1
    assert "Short page text" in chunks[0].text


def test_long_text_produces_multiple_chunks_with_overlap():
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    # Long text with clear sentences
    long_text = (
        "EnterpriseIQ is an AI knowledge assistant. "
        "It provides hybrid search over documents. "
        "It uses cross-encoder reranking for precision. "
        "It provides rich source citations with page numbers. "
        "It runs locally with Ollama and Qwen models."
    )
    pages = [{"page_number": 1, "text": long_text, "char_count": len(long_text)}]
    chunks = chunker.chunk_document(pages, doc_id="doc_long", filename="test.pdf")

    assert len(chunks) > 1
    # Check all chunk IDs are unique
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))


def test_chunks_do_not_cross_pages():
    chunker = TextChunker(chunk_size=200, chunk_overlap=30)
    pages = [
        {"page_number": 1, "text": "Page one content about general company info.", "char_count": 42},
        {"page_number": 2, "text": "Page two content about leave policies.", "char_count": 38},
    ]
    chunks = chunker.chunk_document(pages, doc_id="doc_pages", filename="policy.pdf")

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert "Page one" in chunks[0].text
    assert "Page two" in chunks[1].text

