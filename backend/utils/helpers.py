"""
Helper utilities for EnterpriseIQ.
Provides common utility functions for file handling, validation, and formatting.
"""

import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename to prevent path traversal and invalid characters.

    Removes or replaces characters that are unsafe in filenames across
    Windows, macOS, and Linux filesystems.

    Args:
        filename: The raw filename to sanitize.

    Returns:
        A sanitized filename safe for use on all platforms.

    Example:
        >>> sanitize_filename("../../../etc/passwd.pdf")
        'etcpasswd.pdf'
        >>> sanitize_filename("My Report (Q3 2024).pdf")
        'My_Report_Q3_2024_.pdf'
    """
    # Strip path separators and traversal sequences
    filename = os.path.basename(filename)
    filename = filename.replace("..", "")

    # Replace unsafe characters with underscores
    filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", filename)

    # Collapse multiple underscores/spaces
    filename = re.sub(r"[\s_]+", "_", filename)

    # Strip leading/trailing dots and underscores
    filename = filename.strip("._")

    # Fallback if filename becomes empty
    if not filename:
        filename = f"file_{generate_uuid()[:8]}"

    return filename


def validate_pdf_extension(filename: str) -> bool:
    """
    Validate that a file has a .pdf extension (case-insensitive).

    Args:
        filename: The filename to validate.

    Returns:
        True if the file has a .pdf extension, False otherwise.

    Example:
        >>> validate_pdf_extension("report.pdf")
        True
        >>> validate_pdf_extension("report.PDF")
        True
        >>> validate_pdf_extension("report.docx")
        False
    """
    return Path(filename).suffix.lower() == ".pdf"


def get_file_size_mb(file_path: str | Path) -> float:
    """
    Get the size of a file in megabytes.

    Args:
        file_path: Path to the file.

    Returns:
        File size in megabytes, rounded to 3 decimal places.

    Raises:
        FileNotFoundError: If the file does not exist.
        OSError: If the file cannot be accessed.

    Example:
        >>> get_file_size_mb("/path/to/file.pdf")
        2.345
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    size_bytes = path.stat().st_size
    return round(size_bytes / (1024 * 1024), 3)


def generate_uuid() -> str:
    """
    Generate a new UUID4 string.

    Returns:
        A lowercase UUID4 string (e.g., '550e8400-e29b-41d4-a716-446655440000').

    Example:
        >>> uid = generate_uuid()
        >>> len(uid)
        36
    """
    return str(uuid.uuid4())


def format_timestamp(dt: datetime | None = None, fmt: str = "iso") -> str:
    """
    Format a datetime object as a string.

    Args:
        dt: The datetime to format. If None, uses the current UTC time.
        fmt: Format style. Use 'iso' for ISO 8601, or a strftime format string.

    Returns:
        Formatted timestamp string.

    Example:
        >>> format_timestamp(fmt='iso')
        '2024-01-15T10:30:00+00:00'
        >>> format_timestamp(fmt='%Y-%m-%d')
        '2024-01-15'
    """
    if dt is None:
        dt = datetime.now(timezone.utc)
    if fmt == "iso":
        return dt.isoformat()
    return dt.strftime(fmt)


def safe_path_join(base_dir: str | Path, *parts: str) -> Path:
    """
    Safely join path components, preventing directory traversal attacks.

    Resolves the resulting path and verifies it is still within base_dir.

    Args:
        base_dir: The trusted base directory.
        *parts: Path components to join to the base directory.

    Returns:
        A resolved Path object guaranteed to be within base_dir.

    Raises:
        ValueError: If the resulting path would escape base_dir (path traversal).

    Example:
        >>> safe_path_join("/data/uploads", "user_file.pdf")
        PosixPath('/data/uploads/user_file.pdf')
        >>> safe_path_join("/data/uploads", "../../../etc/passwd")
        ValueError: Path traversal detected ...
    """
    base = Path(base_dir).resolve()
    candidate = (base / Path(*parts)).resolve()

    # Ensure the resolved path is still within the base directory
    try:
        candidate.relative_to(base)
    except ValueError:
        raise ValueError(
            f"Path traversal detected: '{candidate}' is outside base directory '{base}'"
        )

    return candidate
