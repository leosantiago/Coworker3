"""Unit tests for utils.document_reader."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from utils.document_reader import (
    SUPPORTED_EXTENSIONS,
    iter_supported_files,
    read_document,
)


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


# ─────────────────────────────────────────────────────────────────────────────
# Directory iteration (iter_supported_files)
# ─────────────────────────────────────────────────────────────────────────────


def test_supported_extensions_contains_expected_formats():
    assert {".txt", ".md", ".rst", ".pdf", ".docx"} <= SUPPORTED_EXTENSIONS


def test_iter_supported_files_finds_top_level(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.md").write_text("b")
    (tmp_path / "ignored.xyz").write_text("x")

    found = list(iter_supported_files(tmp_path))
    names = [p.name for p in found]
    assert names == ["a.txt", "b.md"]


def test_iter_supported_files_recurses_by_default(tmp_path):
    (tmp_path / "top.txt").write_text("t")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "nested.md").write_text("n")
    deep = sub / "deep"
    deep.mkdir()
    (deep / "buried.rst").write_text("b")

    names = sorted(p.name for p in iter_supported_files(tmp_path))
    assert names == ["buried.rst", "nested.md", "top.txt"]


def test_iter_supported_files_non_recursive_skips_subdirs(tmp_path):
    (tmp_path / "root.txt").write_text("r")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "nested.txt").write_text("n")

    names = [p.name for p in iter_supported_files(tmp_path, recursive=False)]
    assert names == ["root.txt"]


def test_iter_supported_files_extension_match_is_case_insensitive(tmp_path):
    (tmp_path / "shout.TXT").write_text("x")
    (tmp_path / "report.PDF").write_text("x")

    names = sorted(p.name for p in iter_supported_files(tmp_path))
    assert names == ["report.PDF", "shout.TXT"]


def test_iter_supported_files_filters_unsupported(tmp_path):
    (tmp_path / "keep.md").write_text("k")
    (tmp_path / "skip.csv").write_text("a,b")
    (tmp_path / "skip.bin").write_bytes(b"\x00\x01")

    names = [p.name for p in iter_supported_files(tmp_path)]
    assert names == ["keep.md"]


def test_iter_supported_files_empty_directory_yields_nothing(tmp_path):
    assert list(iter_supported_files(tmp_path)) == []


def test_iter_supported_files_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(iter_supported_files(tmp_path / "nope"))


def test_iter_supported_files_file_path_raises_not_a_directory(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    with pytest.raises(NotADirectoryError):
        list(iter_supported_files(f))


def test_iter_supported_files_returns_sorted_order(tmp_path):
    for name in ["c.txt", "a.txt", "b.txt"]:
        (tmp_path / name).write_text("x")

    names = [p.name for p in iter_supported_files(tmp_path)]
    assert names == ["a.txt", "b.txt", "c.txt"]
