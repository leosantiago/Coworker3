"""
Document reader — extracts plain text from various file formats for RAG ingestion.

Supported formats:
    .txt, .md, .rst  — read as-is (UTF-8)
    .pdf             — extracted via pypdf (page by page)
    .docx            — extracted via python-docx (paragraphs + tables)

Usage:
    from utils.document_reader import read_document
    text, fmt = read_document(Path("report.pdf"))
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path


# Maps lowercase suffix → human-readable format name
_FORMAT_LABELS: dict[str, str] = {
    ".txt": "plain text",
    ".md": "Markdown",
    ".rst": "reStructuredText",
    ".pdf": "PDF",
    ".docx": "Word document",
}

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(_FORMAT_LABELS)


def iter_supported_files(directory: Path, recursive: bool = True) -> Iterator[Path]:
    """Yield every supported document file under *directory*, sorted.

    Args:
        directory: Folder to scan.
        recursive: If True (default), descend into subdirectories.

    Raises:
        FileNotFoundError: If the directory does not exist.
        NotADirectoryError: If the path exists but is not a directory.
    """
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    pattern = "**/*" if recursive else "*"
    for path in sorted(directory.glob(pattern)):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def read_document(path: Path) -> tuple[str, str]:
    """
    Extract text from *path* and return ``(text, format_label)``.

    Args:
        path: Absolute or relative path to the file.

    Returns:
        A tuple of (extracted_text, format_label).
        ``format_label`` is a human-readable string such as "PDF".

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not supported.
        ImportError: If the required library for the format is not installed.
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    label = _FORMAT_LABELS.get(suffix)

    if label is None:
        supported = ", ".join(sorted(_FORMAT_LABELS.keys()))
        raise ValueError(
            f"Unsupported file format: '{suffix}'. Supported: {supported}"
        )

    if suffix in (".txt", ".md", ".rst"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        return text, label

    if suffix == ".pdf":
        return _read_pdf(path), label

    if suffix == ".docx":
        return _read_docx(path), label

    # Should never reach here given the guard above
    raise ValueError(f"Unhandled format: {suffix}")


def _read_pdf(path: Path) -> str:
    """Extract text from a PDF using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "pypdf is required to read PDF files. "
            "Install it with: pip install pypdf"
        ) from exc

    reader = PdfReader(str(path))
    pages: list[str] = []
    for i, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(f"[Page {i}]\n{page_text}")

    if not pages:
        return ""
    return "\n\n".join(pages)


def _read_docx(path: Path) -> str:
    """Extract text from a Word .docx file using python-docx."""
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError(
            "python-docx is required to read Word files. "
            "Install it with: pip install python-docx"
        ) from exc

    doc = Document(str(path))
    parts: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n\n".join(parts)
