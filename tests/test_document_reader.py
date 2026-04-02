"""Unit tests for utils.document_reader."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from utils.document_reader import read_document


# ─────────────────────────────────────────────────────────────────────────────
# Plain text / Markdown / RST
# ─────────────────────────────────────────────────────────────────────────────


def _tmp(suffix: str, content: str = "hello world") -> Path:
    """Write *content* to a temporary file and return its Path."""
    f = tempfile.NamedTemporaryFile(
        suffix=suffix, mode="w", encoding="utf-8", delete=False
    )
    f.write(content)
    f.close()
    return Path(f.name)


def test_txt_file_read():
    p = _tmp(".txt", "Plain text content")
    try:
        text, fmt = read_document(p)
        assert text == "Plain text content"
        assert fmt == "plain text"
    finally:
        os.unlink(p)


def test_md_file_read():
    p = _tmp(".md", "# Heading\n\nBody text.")
    try:
        text, fmt = read_document(p)
        assert "# Heading" in text
        assert fmt == "Markdown"
    finally:
        os.unlink(p)


def test_rst_file_read():
    p = _tmp(".rst", "Section\n=======\nBody.")
    try:
        text, fmt = read_document(p)
        assert "Section" in text
        assert fmt == "reStructuredText"
    finally:
        os.unlink(p)


def test_empty_txt_returns_empty_string():
    p = _tmp(".txt", "")
    try:
        text, fmt = read_document(p)
        assert text == ""
    finally:
        os.unlink(p)


# ─────────────────────────────────────────────────────────────────────────────
# Error cases
# ─────────────────────────────────────────────────────────────────────────────


def test_missing_file_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        read_document(Path("/nonexistent/path/file.txt"))


def test_unsupported_extension_raises_value_error():
    p = _tmp(".xyz", "content")
    try:
        with pytest.raises(ValueError, match="Unsupported"):
            read_document(p)
    finally:
        os.unlink(p)


def test_unsupported_extension_lists_supported_formats():
    p = _tmp(".xyz", "x")
    try:
        with pytest.raises(ValueError) as exc_info:
            read_document(p)
        msg = str(exc_info.value)
        assert ".pdf" in msg
        assert ".docx" in msg
        assert ".txt" in msg
    finally:
        os.unlink(p)


# ─────────────────────────────────────────────────────────────────────────────
# Word (.docx)
# ─────────────────────────────────────────────────────────────────────────────


def test_docx_paragraphs_extracted():
    from docx import Document
    doc = Document()
    doc.add_paragraph("First paragraph")
    doc.add_paragraph("Second paragraph")

    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
        tmp = f.name
    doc.save(tmp)

    try:
        text, fmt = read_document(Path(tmp))
        assert "First paragraph" in text
        assert "Second paragraph" in text
        assert fmt == "Word document"
    finally:
        os.unlink(tmp)


def test_docx_table_cells_extracted():
    from docx import Document
    doc = Document()
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Alpha"
    table.cell(1, 1).text = "42"

    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
        tmp = f.name
    doc.save(tmp)

    try:
        text, fmt = read_document(Path(tmp))
        assert "Name" in text
        assert "Alpha" in text
        assert "42" in text
    finally:
        os.unlink(tmp)


def test_docx_empty_paragraphs_skipped():
    from docx import Document
    doc = Document()
    doc.add_paragraph("")
    doc.add_paragraph("Real content")
    doc.add_paragraph("")

    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
        tmp = f.name
    doc.save(tmp)

    try:
        text, fmt = read_document(Path(tmp))
        assert text.strip() == "Real content"
    finally:
        os.unlink(tmp)


# ─────────────────────────────────────────────────────────────────────────────
# PDF (.pdf) — mocked to avoid binary file creation
# ─────────────────────────────────────────────────────────────────────────────


def test_pdf_pages_extracted():
    mock_page1 = MagicMock()
    mock_page1.extract_text.return_value = "Page one content."
    mock_page2 = MagicMock()
    mock_page2.extract_text.return_value = "Page two content."

    mock_reader = MagicMock()
    mock_reader.pages = [mock_page1, mock_page2]

    p = _tmp(".pdf", "")
    try:
        # PdfReader is imported inside _read_pdf, so patch at the module level
        with patch("pypdf.PdfReader", return_value=mock_reader):
            text, fmt = read_document(p)
        assert "Page one content." in text
        assert "Page two content." in text
        assert "[Page 1]" in text
        assert "[Page 2]" in text
        assert fmt == "PDF"
    finally:
        os.unlink(p)


def test_pdf_empty_pages_skipped():
    mock_page1 = MagicMock()
    mock_page1.extract_text.return_value = ""
    mock_page2 = MagicMock()
    mock_page2.extract_text.return_value = "Actual content."

    mock_reader = MagicMock()
    mock_reader.pages = [mock_page1, mock_page2]

    p = _tmp(".pdf", "")
    try:
        with patch("pypdf.PdfReader", return_value=mock_reader):
            text, fmt = read_document(p)
        assert "[Page 1]" not in text
        assert "Actual content." in text
    finally:
        os.unlink(p)


def test_pdf_all_empty_pages_returns_empty_string():
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "   "

    mock_reader = MagicMock()
    mock_reader.pages = [mock_page]

    p = _tmp(".pdf", "")
    try:
        with patch("pypdf.PdfReader", return_value=mock_reader):
            text, fmt = read_document(p)
        assert text == ""
    finally:
        os.unlink(p)
