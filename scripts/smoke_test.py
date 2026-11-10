#!/usr/bin/env python3
"""
Smoke Test Script for EnterpriseIQ.

End-to-end test that verifies:
1. Backend /health endpoint responds
2. Document upload works
3. Chat/query works with a document

Usage:
    python scripts/smoke_test.py [--backend-url http://localhost:8000] [--pdf /path/to/test.pdf]
"""

import argparse
import sys
import time
from pathlib import Path

try:
    import httpx
except ImportError:
    print("ERROR: httpx not installed. Run: pip install httpx")
    sys.exit(1)


def check_health(client: httpx.Client, base_url: str) -> bool:
    """Test the /api/health endpoint."""
    print("\n[1/3] Checking /api/health endpoint...")
    try:
        response = client.get(f"{base_url}/api/health", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print(f"  ✅ Health check passed: {data}")
            return True
        else:
            print(f"  ❌ Health check failed: HTTP {response.status_code}")
            print(f"     Response: {response.text[:200]}")
            return False
    except httpx.ConnectError:
        print(f"  ❌ Cannot connect to {base_url}. Is the backend running?")
        return False
    except Exception as e:
        print(f"  ❌ Health check error: {e}")
        return False


def upload_pdf(client: httpx.Client, base_url: str, pdf_path: Path) -> str | None:
    """Test document upload."""
    print(f"\n[2/3] Uploading PDF: {pdf_path.name}...")
    try:
        with open(pdf_path, "rb") as f:
            files = {"file": (pdf_path.name, f, "application/pdf")}
            response = client.post(
                f"{base_url}/api/upload",
                files=files,
                timeout=120,
            )

        if response.status_code in (200, 201):
            data = response.json()
            doc_id = data.get("doc_id") or data.get("id")
            print(f"  ✅ Upload successful. Document ID: {doc_id}")
            print(f"     Chunks indexed: {data.get('chunk_count', 'N/A')}")
            return doc_id
        else:
            print(f"  ❌ Upload failed: HTTP {response.status_code}")
            print(f"     Response: {response.text[:300]}")
            return None
    except FileNotFoundError:
        print(f"  ❌ PDF file not found: {pdf_path}")
        return None
    except Exception as e:
        print(f"  ❌ Upload error: {e}")
        return None


def test_chat(client: httpx.Client, base_url: str) -> bool:
    """Test a chat query."""
    print("\n[3/3] Testing chat endpoint...")
    query = "What is this document about? Please summarize."
    try:
        payload = {"question": query}
        response = client.post(
            f"{base_url}/api/chat",
            json=payload,
            timeout=120,
        )

        if response.status_code == 200:
            data = response.json()
            answer = data.get("answer", "")
            citations = data.get("citations", [])
            print(f"  ✅ Chat response received.")
            print(f"     Query: {query}")
            print(f"     Answer (first 200 chars): {answer[:200]}...")
            print(f"     Citations: {len(citations)} retrieved")
            return True
        else:
            print(f"  ❌ Chat failed: HTTP {response.status_code}")
            print(f"     Response: {response.text[:300]}")
            return False
    except Exception as e:
        print(f"  ❌ Chat error: {e}")
        return False


def create_minimal_test_pdf(path: Path) -> bool:
    """Create a minimal test PDF if no PDF is provided."""
    try:
        import fitz  # pymupdf

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            "EnterpriseIQ Smoke Test Document\n\n"
            "This is a test document for verifying the EnterpriseIQ pipeline.\n"
            "It contains sample text to test document ingestion and retrieval.\n\n"
            "Key information:\n"
            "- Project: EnterpriseIQ\n"
            "- Version: 1.0.0\n"
            "- Purpose: Smoke testing the RAG pipeline\n"
            "- Status: Testing in progress\n",
            fontsize=12,
        )
        doc.save(str(path))
        doc.close()
        print(f"  Created test PDF: {path}")
        return True
    except ImportError:
        print("  ⚠️  PyMuPDF not available to create test PDF. Provide --pdf argument.")
        return False
    except Exception as e:
        print(f"  ⚠️  Could not create test PDF: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="EnterpriseIQ End-to-End Smoke Test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--backend-url",
        default="http://localhost:8000",
        help="Backend API URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        help="Path to a PDF file to upload (creates a minimal test PDF if not provided)",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Skip the upload test (useful if documents are already indexed)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  EnterpriseIQ Smoke Test")
    print("=" * 60)
    print(f"  Backend URL: {args.backend_url}")

    results = {}

    with httpx.Client() as client:
        # Test 1: Health check
        results["health"] = check_health(client, args.backend_url)
        if not results["health"]:
            print("\n❌ SMOKE TEST FAILED: Backend is not reachable.")
            sys.exit(1)

        # Test 2: Upload
        if not args.skip_upload:
            pdf_path = args.pdf
            if pdf_path is None:
                pdf_path = Path("data/uploads/smoke_test.pdf")
                print(f"\n  No PDF provided, creating test PDF at {pdf_path}...")
                pdf_path.parent.mkdir(parents=True, exist_ok=True)
                if not create_minimal_test_pdf(pdf_path):
                    print("  ⚠️  Skipping upload test (no PDF available).")
                    results["upload"] = None
                else:
                    results["upload"] = upload_pdf(client, args.backend_url, pdf_path) is not None
            else:
                results["upload"] = upload_pdf(client, args.backend_url, pdf_path) is not None

            if results["upload"]:
                # Wait briefly for indexing to complete
                print("  Waiting 3s for indexing to settle...")
                time.sleep(3)
        else:
            print("\n[2/3] Upload test skipped.")
            results["upload"] = None

        # Test 3: Chat
        results["chat"] = test_chat(client, args.backend_url)

    # Summary
    print("\n" + "=" * 60)
    print("  Smoke Test Summary")
    print("=" * 60)
    passed = 0
    total = 0
    for test_name, result in results.items():
        if result is None:
            status = "⏭️  SKIPPED"
        elif result:
            status = "✅ PASSED"
            passed += 1
            total += 1
        else:
            status = "❌ FAILED"
            total += 1

        print(f"  {test_name.upper():10s}: {status}")

    print(f"\n  Result: {passed}/{total} tests passed")

    if total > 0 and passed == total:
        print("  🎉 All smoke tests passed!")
        sys.exit(0)
    else:
        print("  ⚠️  Some tests failed. Check output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
