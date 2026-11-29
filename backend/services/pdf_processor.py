"""
backend/services/pdf_processor.py
PDF text extraction using PyMuPDF (fitz).

Provides:
  - PDFExtractionError: raised on corrupted/scanned/password-protected PDFs
  - PDFProcessor: page-level text extraction with cleaning and validation
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import fitz  # PyMuPDF

from backend.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class PDFExtractionError(Exception):
    """Raised when a PDF cannot be extracted due to corruption, encryption,
    missing text (scanned), or other structural issues."""


# ---------------------------------------------------------------------------
# PDFProcessor
# ---------------------------------------------------------------------------

class PDFProcessor:
    """Extract text from PDF files page-by-page using PyMuPDF."""

    # Heuristic thresholds
    NEAR_EMPTY_THRESHOLD = 50   # chars per page → log a warning
    SCANNED_TOTAL_THRESHOLD = 100  # total chars for a multi-page doc → scanned

    # Header/footer detection: lines within this many non-empty lines of the
    # top or bottom of a page that recur on at least this share of pages.
    HEADER_FOOTER_EDGE_LINES = 3
    HEADER_FOOTER_MIN_PAGE_RATIO = 0.5
    _PAGE_NUMBER_RE = re.compile(r"^(page\s*)?\d+(\s*(of|/)\s*\d+)?$", re.IGNORECASE)

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def extract_pages(self, pdf_path: str) -> List[Dict]:
        """
        Open *pdf_path* and extract text from every page.

        Returns
        -------
        List[Dict] with one entry per page::

            {
                "page_number": int,   # 1-based
                "text":        str,   # cleaned text
                "char_count":  int,   # len(text)
            }

        Raises
        ------
        PDFExtractionError
            If the file is corrupted, password-protected, or appears to be a
            purely scanned document (no extractable text).
        """
        path = Path(pdf_path)
        if not path.exists():
            raise PDFExtractionError(f"File not found: {pdf_path}")

        # Open — catches corrupted / password-protected PDFs
        doc = self._open_pdf(pdf_path)
        try:
            if doc.is_encrypted:
                raise PDFExtractionError(
                    f"PDF is password-protected and cannot be read: {pdf_path}"
                )

            cleaned_pages = [self._clean_text(doc[idx].get_text("text")) for idx in range(len(doc))]
            cleaned_pages = self._strip_headers_footers(cleaned_pages)

            pages: List[Dict] = []
            for idx, cleaned in enumerate(cleaned_pages):
                char_count = len(cleaned)

                if char_count < self.NEAR_EMPTY_THRESHOLD:
                    logger.warning(
                        "Near-empty page detected",
                        pdf_path=pdf_path,
                        page_number=idx + 1,
                        char_count=char_count,
                    )

                pages.append(
                    {
                        "page_number": idx + 1,  # 1-based
                        "text": cleaned,
                        "char_count": char_count,
                    }
                )

            # Scanned-PDF heuristic: multi-page doc with almost no text
            if len(pages) > 1:
                total_chars = sum(p["char_count"] for p in pages)
                if total_chars < self.SCANNED_TOTAL_THRESHOLD:
                    raise PDFExtractionError(
                        f"PDF appears to be a scanned document with no extractable text "
                        f"(total chars={total_chars}): {pdf_path}"
                    )

            logger.info(
                "PDF extracted",
                pdf_path=pdf_path,
                page_count=len(pages),
                total_chars=sum(p["char_count"] for p in pages),
            )
            return pages

        finally:
            doc.close()

    def get_page_count(self, pdf_path: str) -> int:
        """Return the number of pages in *pdf_path*."""
        doc = self._open_pdf(pdf_path)
        try:
            return len(doc)
        finally:
            doc.close()

    def validate_pdf(self, pdf_path: str) -> bool:
        """
        Return *True* if *pdf_path* is a valid, readable PDF file.

        Returns *False* (instead of raising) for any validation failure so
        callers can use it as a boolean guard.
        """
        try:
            path = Path(pdf_path)
            if not path.exists() or path.stat().st_size == 0:
                return False
            doc = self._open_pdf(pdf_path)
            encrypted = doc.is_encrypted
            doc.close()
            return not encrypted
        except PDFExtractionError:
            return False

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _open_pdf(self, pdf_path: str) -> fitz.Document:
        """
        Open a PDF with fitz, translating fitz errors into PDFExtractionError.
        """
        try:
            doc = fitz.open(pdf_path)
            return doc
        except fitz.FileDataError as exc:
            raise PDFExtractionError(
                f"Corrupted or invalid PDF file: {pdf_path} — {exc}"
            ) from exc
        except Exception as exc:
            raise PDFExtractionError(
                f"Failed to open PDF: {pdf_path} — {exc}"
            ) from exc

    @staticmethod
    def _normalise_edge_line(line: str) -> str:
        """Key used to recognise the same header/footer on different pages
        ("Page 3 of 9" and "Page 4 of 9" share a key)."""
        return re.sub(r"\d+", "#", line.strip().lower())

    def _strip_headers_footers(self, pages: List[str]) -> List[str]:
        """Remove running headers/footers and bare page-number lines.

        A line is treated as a header/footer when it sits within
        ``HEADER_FOOTER_EDGE_LINES`` non-empty lines of a page's top or bottom
        and (after digits are normalised) appears in that position on at least
        ``HEADER_FOOTER_MIN_PAGE_RATIO`` of the pages (minimum two pages).
        """
        edge = self.HEADER_FOOTER_EDGE_LINES

        def edge_indices(lines: List[str]) -> List[int]:
            non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
            return sorted(set(non_empty[:edge] + non_empty[-edge:]))

        split_pages = [p.split("\n") for p in pages]

        repeated: set = set()
        if len(pages) >= 2:
            counts: Dict[str, int] = {}
            for lines in split_pages:
                for key in {self._normalise_edge_line(lines[i]) for i in edge_indices(lines)}:
                    counts[key] = counts.get(key, 0) + 1
            min_pages = max(2, int(len(pages) * self.HEADER_FOOTER_MIN_PAGE_RATIO + 0.999))
            repeated = {k for k, n in counts.items() if n >= min_pages}

        result: List[str] = []
        for lines in split_pages:
            drop = {
                i for i in edge_indices(lines)
                if self._normalise_edge_line(lines[i]) in repeated
                or self._PAGE_NUMBER_RE.match(lines[i].strip())
            }
            kept = "\n".join(ln for i, ln in enumerate(lines) if i not in drop)
            result.append(re.sub(r"\n{3,}", "\n\n", kept).strip())
        return result

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Clean raw page text:
        - Remove form-feed characters (\\f)
        - Normalise CRLF → LF
        - Collapse runs of blank lines (> 2 consecutive newlines → 2)
        - Strip trailing whitespace from each line
        - Strip leading/trailing whitespace from the whole block
        """
        # Remove form-feed
        text = text.replace("\f", "")
        # Normalise CRLF
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Strip trailing whitespace and collapse runs of spaces per line
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
        text = "\n".join(lines)
        # Collapse more than two consecutive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
