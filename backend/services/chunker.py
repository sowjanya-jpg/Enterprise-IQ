"""
backend/services/chunker.py
Recursive character-level text splitting with page-boundary preservation.

Provides:
  - TextChunker: splits page-level text into overlapping chunks with metadata
"""

from __future__ import annotations

from typing import Dict, List, Optional

from backend.config import get_config
from backend.models.chunk import Chunk
from backend.utils.logging import get_logger

logger = get_logger(__name__)

# Ordered separator hierarchy for recursive splitting
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# LangChain's splitter is the primary implementation; the built-in recursive
# splitter below is a dependency-free fallback with the same semantics.
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    LANGCHAIN_SPLITTER_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on installed extras
    RecursiveCharacterTextSplitter = None  # type: ignore[assignment]
    LANGCHAIN_SPLITTER_AVAILABLE = False


# ---------------------------------------------------------------------------
# TextChunker
# ---------------------------------------------------------------------------

class TextChunker:
    """
    Recursive character text splitter that keeps chunks within a single page.

    Parameters
    ----------
    chunk_size:    Maximum number of characters per chunk (default from config).
    chunk_overlap: Number of characters of overlap between consecutive chunks.
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> None:
        cfg = get_config()
        self.chunk_size = chunk_size if chunk_size is not None else cfg.chunk_size
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else cfg.chunk_overlap

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def chunk_document(
        self,
        pages: List[Dict],
        doc_id: str,
        filename: str,
    ) -> List[Chunk]:
        """
        Split extracted pages into chunks, never crossing page boundaries.

        Parameters
        ----------
        pages:    Output of PDFProcessor.extract_pages() — list of dicts with
                  ``page_number``, ``text``, ``char_count``.
        doc_id:   Unique document identifier.
        filename: Original filename for metadata.

        Returns
        -------
        List[Chunk]
        """
        all_chunks: List[Chunk] = []

        for page in pages:
            page_number = page["page_number"]
            text = page["text"]

            if not text.strip():
                # Empty page → no chunks
                logger.debug(
                    "Skipping empty page",
                    doc_id=doc_id,
                    page_number=page_number,
                )
                continue

            metadata = {
                "doc_id": doc_id,
                "filename": filename,
                "page_number": page_number,
            }
            page_chunks = self.split_text(text, metadata)

            # Assign chunk IDs using zero-based chunk index within the page
            for chunk_index, chunk in enumerate(page_chunks):
                chunk.chunk_id = f"{doc_id}_p{page_number}_c{chunk_index}"

            all_chunks.extend(page_chunks)

        logger.info(
            "Document chunked",
            doc_id=doc_id,
            filename=filename,
            total_chunks=len(all_chunks),
            pages_processed=len(pages),
        )
        return all_chunks

    def split_text(self, text: str, metadata: dict) -> List[Chunk]:
        """
        Recursively split *text* into chunks and wrap each in a Chunk object.

        Parameters
        ----------
        text:     Raw page text.
        metadata: Dict with doc_id, filename, page_number.

        Returns
        -------
        List[Chunk] with char_start / char_end tracking original positions.
        """
        # Get raw text spans with original char positions
        if LANGCHAIN_SPLITTER_AVAILABLE:
            spans = self._langchain_split(text)
        else:
            spans = self._recursive_split(text, _SEPARATORS)

        chunks: List[Chunk] = []
        doc_id = metadata.get("doc_id", "")
        filename = metadata.get("filename", "")
        page_number = metadata.get("page_number", 0)

        for span_text, char_start, char_end in spans:
            chunk = Chunk(
                chunk_id="",  # filled in by chunk_document
                doc_id=doc_id,
                filename=filename,
                page_number=page_number,
                text=span_text,
                char_start=char_start,
                char_end=char_end,
            )
            chunks.append(chunk)

        return chunks

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _langchain_split(self, text: str) -> List[tuple]:
        """Split with LangChain's RecursiveCharacterTextSplitter.

        ``add_start_index`` gives each piece's offset in the page text, which
        keeps char_start / char_end accurate for citations.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=_SEPARATORS,
            add_start_index=True,
        )
        spans: List[tuple] = []
        for doc in splitter.create_documents([text]):
            start = int(doc.metadata.get("start_index", 0))
            spans.append((doc.page_content, start, start + len(doc.page_content)))
        return spans if spans else [(text, 0, len(text))]

    def _recursive_split(
        self,
        text: str,
        separators: List[str],
        offset: int = 0,
    ) -> List[tuple]:
        """
        Return a list of (chunk_text, abs_char_start, abs_char_end) tuples.

        The algorithm mirrors LangChain's RecursiveCharacterTextSplitter:
        1. Try to split on the first separator that appears in the text.
        2. Merge short splits back into chunks up to chunk_size.
        3. Recurse on splits that are still too long, using the next separator.
        4. Apply overlap when assembling the final chunk list.
        """
        # Base case: text fits in one chunk
        if len(text) <= self.chunk_size:
            return [(text, offset, offset + len(text))]

        # Find the first separator that appears in the text
        sep = ""
        new_separators: List[str] = []
        for i, s in enumerate(separators):
            if s == "" or s in text:
                sep = s
                new_separators = separators[i + 1:]
                break

        # Split on chosen separator
        if sep == "":
            # Character-level fallback: slice directly
            return self._hard_split(text, offset)

        raw_parts = text.split(sep)

        # Re-attach separator to parts (except the last) so positions stay valid
        # and rebuild absolute offsets for each part.
        parts_with_offsets: List[tuple] = []  # (part_text, abs_start)
        cursor = offset
        for idx, part in enumerate(raw_parts):
            part_with_sep = part + (sep if idx < len(raw_parts) - 1 else "")
            parts_with_offsets.append((part_with_sep, cursor))
            cursor += len(part_with_sep)

        # Merge small parts into chunks, recurse on large parts
        result: List[tuple] = []  # (text, abs_start, abs_end)
        current_text = ""
        current_start = offset

        for part_text, part_start in parts_with_offsets:
            # Stripped part for size evaluation (we store original)
            candidate = (current_text + part_text) if current_text else part_text

            if len(candidate) <= self.chunk_size:
                if not current_text:
                    current_start = part_start
                current_text = candidate
            else:
                # Flush current buffer
                if current_text.strip():
                    result.append(
                        (current_text, current_start, current_start + len(current_text))
                    )

                # Handle the part itself
                if len(part_text) > self.chunk_size and new_separators:
                    # Recurse with finer separator
                    sub = self._recursive_split(part_text, new_separators, offset=part_start)
                    result.extend(sub)
                    # Seed overlap from the last sub-chunk
                    if sub:
                        last_text, last_start, last_end = sub[-1]
                        overlap_text = last_text[-self.chunk_overlap:]
                        overlap_start = last_end - len(overlap_text)
                        current_text = overlap_text
                        current_start = overlap_start
                    else:
                        current_text = ""
                        current_start = part_start + len(part_text)
                else:
                    # Seed overlap from previous buffer
                    overlap_text = current_text[-self.chunk_overlap:] if current_text else ""
                    overlap_start = (
                        current_start + len(current_text) - len(overlap_text)
                        if current_text
                        else part_start
                    )
                    current_text = overlap_text + part_text
                    current_start = overlap_start if overlap_text else part_start

        # Flush remaining buffer
        if current_text.strip():
            result.append(
                (current_text, current_start, current_start + len(current_text))
            )

        return result if result else [(text, offset, offset + len(text))]

    def _hard_split(self, text: str, offset: int) -> List[tuple]:
        """
        Last-resort character-level split when no separator works.
        Produces chunks of chunk_size with chunk_overlap overlap.
        """
        result = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            result.append((chunk_text, offset + start, offset + end))
            if end >= len(text):
                break
            start += self.chunk_size - self.chunk_overlap
        return result
