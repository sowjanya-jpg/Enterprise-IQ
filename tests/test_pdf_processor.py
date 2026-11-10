"""
tests/test_pdf_processor.py
Unit tests for PDFProcessor using PyMuPDF (fitz).
"""

import tempfile
from pathlib import Path
import fitz
import pytest

from backend.services.pdf_processor import PDFExtractionError, PDFProcessor


def _create_sample_pdf(pages_text: list[str]) -> str:
    """Helper to generate a temporary multi-page PDF on Windows safely."""
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp_path = tmp.name
    tmp.close()  # Must close handle before fitz writes to it on Windows

    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((50, 72), text)
    doc.save(tmp_path)
    doc.close()
    return tmp_path


def test_extract_pages_basic():
    pdf_path = _create_sample_pdf([
        "Page 1 content about company policies, employee benefits, code of conduct, and guidelines.",
        "Page 2 content about annual leaves, paid time off, parental leave, and public holidays.",
    ])
    processor = PDFProcessor()
    pages = processor.extract_pages(pdf_path)

    assert len(pages) == 2
    assert pages[0]["page_number"] == 1
    assert "Page 1 content" in pages[0]["text"]
    assert pages[1]["page_number"] == 2
    assert "Page 2 content" in pages[1]["text"]
    Path(pdf_path).unlink(missing_ok=True)


def test_page_numbers_are_one_based():
    pdf_path = _create_sample_pdf(["First page text with sufficient characters to pass threshold."])
    processor = PDFProcessor()
    pages = processor.extract_pages(pdf_path)

    assert pages[0]["page_number"] == 1
    Path(pdf_path).unlink(missing_ok=True)


def test_text_cleaning_whitespace():
    pdf_path = _create_sample_pdf(["This   is   a   test    with   irregular     spacing."])
    processor = PDFProcessor()
    pages = processor.extract_pages(pdf_path)

    assert "   " not in pages[0]["text"]
    Path(pdf_path).unlink(missing_ok=True)


def test_corrupted_pdf_raises_error():
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp_path = tmp.name
    tmp.write(b"NOT A REAL PDF FILE HEADER 1234567890")
    tmp.close()

    processor = PDFProcessor()
    with pytest.raises(PDFExtractionError):
        processor.extract_pages(tmp_path)
    Path(tmp_path).unlink(missing_ok=True)


def test_validate_pdf():
    valid_pdf = _create_sample_pdf(["Valid document content."])
    processor = PDFProcessor()
    assert processor.validate_pdf(valid_pdf) is True

    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp_path = tmp.name
    tmp.write(b"garbage content")
    tmp.close()
    assert processor.validate_pdf(tmp_path) is False

    Path(valid_pdf).unlink(missing_ok=True)
    Path(tmp_path).unlink(missing_ok=True)
