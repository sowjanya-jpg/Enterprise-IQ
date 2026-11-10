#!/usr/bin/env python3
"""
Build Index Script for EnterpriseIQ.

Rebuilds the FAISS vector index and BM25 sparse index from all PDFs
in the data/uploads/ directory.

This is useful for:
- Initial index creation
- Full index rebuild after adding/removing many documents
- Recovery after index corruption

Usage:
    python scripts/build_index.py [--config config/app.yaml] [--force]
"""

import argparse
import sys
import time
from pathlib import Path

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_config(config_path: Path) -> dict:
    """Load application configuration from YAML."""
    try:
        import yaml

        with open(config_path) as f:
            return yaml.safe_load(f)
    except ImportError:
        print("ERROR: PyYAML not installed. Run: pip install pyyaml")
        sys.exit(1)
    except FileNotFoundError:
        print(f"ERROR: Config file not found: {config_path}")
        sys.exit(1)


def discover_pdfs(upload_dir: Path) -> list[Path]:
    """Find all PDF files in the upload directory."""
    pdfs = list(upload_dir.glob("*.pdf")) + list(upload_dir.glob("*.PDF"))
    return sorted(pdfs)


def extract_text_from_pdf(pdf_path: Path) -> list[dict]:
    """Extract text chunks from a PDF file using PyMuPDF."""
    try:
        import fitz  # pymupdf
    except ImportError:
        print("ERROR: PyMuPDF not installed. Run: pip install pymupdf")
        sys.exit(1)

    chunks = []
    try:
        doc = fitz.open(str(pdf_path))
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                chunks.append(
                    {
                        "text": text,
                        "metadata": {
                            "source": pdf_path.name,
                            "page": page_num,
                            "total_pages": len(doc),
                        },
                    }
                )
        doc.close()
    except Exception as e:
        print(f"  ⚠️  Error reading {pdf_path.name}: {e}")

    return chunks


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap

    return chunks


def build_embeddings(texts: list[str], model_config: dict) -> list:
    """Generate embeddings for text chunks."""
    print(f"  Generating embeddings for {len(texts)} chunks...")

    # Try Ollama first, fall back to sentence-transformers
    try:
        import httpx

        base_url = model_config.get("embedding", {}).get("base_url", "http://localhost:11434")
        model = model_config.get("embedding", {}).get("model", "nomic-embed-text")

        # Quick check if Ollama is available
        response = httpx.get(f"{base_url}/api/tags", timeout=5)
        if response.status_code == 200:
            print(f"  Using Ollama embedding model: {model}")
            embeddings = []
            for i, text in enumerate(texts, 1):
                if i % 50 == 0:
                    print(f"    Embedded {i}/{len(texts)} chunks...")
                resp = httpx.post(
                    f"{base_url}/api/embeddings",
                    json={"model": model, "prompt": text},
                    timeout=30,
                )
                resp.raise_for_status()
                embeddings.append(resp.json()["embedding"])
            return embeddings
    except Exception as e:
        print(f"  Ollama unavailable ({e}), falling back to sentence-transformers...")

    # Fallback: sentence-transformers
    try:
        from sentence_transformers import SentenceTransformer

        fallback_model = model_config.get("embedding", {}).get(
            "fallback_model", "all-MiniLM-L6-v2"
        )
        print(f"  Using sentence-transformers model: {fallback_model}")
        model = SentenceTransformer(fallback_model)
        embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
        return embeddings.tolist()
    except ImportError:
        print("ERROR: Neither Ollama nor sentence-transformers is available.")
        sys.exit(1)


def build_faiss_index(embeddings: list, index_path: Path) -> None:
    """Build and save FAISS IndexFlatIP index."""
    try:
        import faiss
        import numpy as np
    except ImportError as e:
        print(f"ERROR: Missing dependency: {e}")
        sys.exit(1)

    vectors = np.array(embeddings, dtype=np.float32)
    dimension = vectors.shape[1]

    # Normalize for cosine similarity with IndexFlatIP
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    print(f"  FAISS index saved: {index_path} ({index.ntotal} vectors, dim={dimension})")


def build_bm25_index(texts: list[str], bm25_path: Path) -> None:
    """Build and save BM25 sparse index."""
    try:
        import pickle

        from rank_bm25 import BM25Okapi
    except ImportError as e:
        print(f"ERROR: Missing dependency: {e}")
        sys.exit(1)

    tokenized = [text.lower().split() for text in texts]
    bm25 = BM25Okapi(tokenized)

    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25, f)
    print(f"  BM25 index saved: {bm25_path} ({len(texts)} documents)")


def save_metadata(all_chunks: list[dict], metadata_path: Path) -> None:
    """Save chunk metadata to JSON."""
    import json

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    print(f"  Metadata saved: {metadata_path} ({len(all_chunks)} chunks)")


def main():
    parser = argparse.ArgumentParser(
        description="EnterpriseIQ Index Builder — Rebuild FAISS + BM25 index from uploads",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "app.yaml",
        help="Path to app config YAML (default: config/app.yaml)",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=PROJECT_ROOT / "config" / "models.yaml",
        help="Path to models config YAML (default: config/models.yaml)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild index even if it already exists",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  EnterpriseIQ Index Builder")
    print("=" * 60)

    # Load configs
    config = load_config(args.config)
    model_config = load_config(args.models_config)

    upload_dir = PROJECT_ROOT / config.get("storage", {}).get("upload_dir", "data/uploads")
    vector_store_dir = PROJECT_ROOT / config.get("storage", {}).get(
        "vector_store_dir", "data/vector_store"
    )
    metadata_dir = PROJECT_ROOT / config.get("storage", {}).get("metadata_dir", "data/metadata")
    chunk_size = config.get("chunking", {}).get("chunk_size", 800)
    chunk_overlap = config.get("chunking", {}).get("chunk_overlap", 100)

    faiss_index_path = vector_store_dir / "faiss.index"
    bm25_index_path = vector_store_dir / "bm25.pkl"
    chunks_metadata_path = metadata_dir / "chunks.json"

    print(f"  Upload dir:     {upload_dir}")
    print(f"  Vector store:   {vector_store_dir}")
    print(f"  Chunk size:     {chunk_size} | Overlap: {chunk_overlap}")

    # Check if index already exists
    if faiss_index_path.exists() and not args.force:
        print(f"\n  ⚠️  Index already exists at {faiss_index_path}")
        print("  Use --force to rebuild. Exiting.")
        sys.exit(0)

    # Discover PDFs
    pdfs = discover_pdfs(upload_dir)
    if not pdfs:
        print(f"\n  ⚠️  No PDF files found in {upload_dir}")
        print("  Upload PDFs first, then run this script.")
        sys.exit(0)

    print(f"\n  Found {len(pdfs)} PDF(s) to index:")
    for pdf in pdfs:
        print(f"    - {pdf.name}")

    # Extract and chunk text
    print("\n  Extracting and chunking text...")
    all_chunks = []
    start_time = time.time()

    for pdf_path in pdfs:
        print(f"  Processing: {pdf_path.name}")
        pages = extract_text_from_pdf(pdf_path)
        for page_data in pages:
            sub_chunks = chunk_text(page_data["text"], chunk_size, chunk_overlap)
            for i, chunk_text_str in enumerate(sub_chunks):
                all_chunks.append(
                    {
                        "text": chunk_text_str,
                        "metadata": {
                            **page_data["metadata"],
                            "chunk_index": i,
                        },
                    }
                )

    print(f"  Total chunks: {len(all_chunks)} (from {len(pdfs)} PDFs)")

    if not all_chunks:
        print("  ⚠️  No text extracted. PDFs may be image-only. Exiting.")
        sys.exit(1)

    texts = [c["text"] for c in all_chunks]

    # Build embeddings
    print("\n  Building vector embeddings...")
    embeddings = build_embeddings(texts, model_config)

    # Build FAISS index
    print("\n  Building FAISS index...")
    build_faiss_index(embeddings, faiss_index_path)

    # Build BM25 index
    print("\n  Building BM25 index...")
    build_bm25_index(texts, bm25_index_path)

    # Save metadata
    print("\n  Saving chunk metadata...")
    save_metadata(all_chunks, chunks_metadata_path)

    elapsed = time.time() - start_time
    print(f"\n✅ Index build complete in {elapsed:.1f}s")
    print(f"   - {len(pdfs)} PDFs processed")
    print(f"   - {len(all_chunks)} chunks indexed")
    print(f"   - FAISS index: {faiss_index_path}")
    print(f"   - BM25 index:  {bm25_index_path}")
    print(f"   - Metadata:    {chunks_metadata_path}")


if __name__ == "__main__":
    main()
