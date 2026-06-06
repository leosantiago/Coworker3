"""Unit tests for the ingest_document function tool."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from models.job import JobState
from tests.conftest import make_run_context, call_tool


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


class _StubRetriever:
    """Records ingest/ingest_shared calls; configurable _shared_store presence."""

    def __init__(self, has_shared_store: bool = True) -> None:
        self.ingested: list[tuple[str, str]] = []
        self.ingested_shared: list[tuple[str, str]] = []
        # The tool inspects ._shared_store directly to decide if global is allowed
        self._shared_store = MagicMock() if has_shared_store else None

    def ingest(self, text: str, source: str = "unknown") -> int:
        self.ingested.append((text, source))
        return 3

    def ingest_shared(self, text: str, source: str = "unknown") -> int:
        if self._shared_store is None:
            raise RuntimeError("no shared store")
        self.ingested_shared.append((text, source))
        return 5


def _ctx_with_retriever(retriever: _StubRetriever):
    state = JobState(description="ingest test")
    ctx = make_run_context(state)
    ctx.context.retriever = retriever
    return ctx


# ─────────────────────────────────────────────────────────────────────────────
# Error paths
# ─────────────────────────────────────────────────────────────────────────────


async def test_missing_path_returns_not_found():
    from tools.function_tools import ingest_document

    ctx = _ctx_with_retriever(_StubRetriever())
    result = await call_tool(ingest_document, ctx, path="does/not/exist.txt")

    assert "not found" in result.lower()


async def test_invalid_scope_returns_error():
    from tools.function_tools import ingest_document

    ctx = _ctx_with_retriever(_StubRetriever())
    result = await call_tool(ingest_document, ctx, path="x", scope="bogus")

    assert "invalid scope" in result.lower()


async def test_global_scope_without_shared_store_returns_error(tmp_path):
    from tools.function_tools import ingest_document

    file = tmp_path / "note.txt"
    file.write_text("hello world", encoding="utf-8")

    ctx = _ctx_with_retriever(_StubRetriever(has_shared_store=False))
    result = await call_tool(ingest_document, ctx, path=str(file), scope="global")

    assert "shared kb is not configured" in result.lower()


async def test_empty_file_is_skipped(tmp_path):
    from tools.function_tools import ingest_document

    file = tmp_path / "empty.txt"
    file.write_text("   \n  ", encoding="utf-8")

    retriever = _StubRetriever()
    ctx = _ctx_with_retriever(retriever)
    result = await call_tool(ingest_document, ctx, path=str(file))

    assert "skipped" in result.lower()
    assert retriever.ingested == []


# ─────────────────────────────────────────────────────────────────────────────
# Happy paths
# ─────────────────────────────────────────────────────────────────────────────


async def test_single_file_ingests_into_job_kb(tmp_path):
    from tools.function_tools import ingest_document

    file = tmp_path / "notes.txt"
    file.write_text("Some helpful content.", encoding="utf-8")

    retriever = _StubRetriever()
    ctx = _ctx_with_retriever(retriever)
    result = await call_tool(ingest_document, ctx, path=str(file))

    assert "job kb" in result.lower()
    assert "notes.txt" in result
    assert len(retriever.ingested) == 1
    text, source = retriever.ingested[0]
    assert text == "Some helpful content."
    assert source == "notes.txt"
    assert retriever.ingested_shared == []


async def test_single_file_with_global_scope_ingests_into_shared_kb(tmp_path):
    from tools.function_tools import ingest_document

    file = tmp_path / "policy.md"
    file.write_text("# Policy\nText.", encoding="utf-8")

    retriever = _StubRetriever()
    ctx = _ctx_with_retriever(retriever)
    result = await call_tool(ingest_document, ctx, path=str(file), scope="global")

    assert "shared kb" in result.lower()
    assert len(retriever.ingested_shared) == 1
    assert retriever.ingested_shared[0][1] == "policy.md"
    assert retriever.ingested == []


async def test_scope_case_insensitive(tmp_path):
    from tools.function_tools import ingest_document

    file = tmp_path / "x.txt"
    file.write_text("data", encoding="utf-8")

    retriever = _StubRetriever()
    ctx = _ctx_with_retriever(retriever)
    result = await call_tool(ingest_document, ctx, path=str(file), scope="GLOBAL")

    assert "shared kb" in result.lower()
    assert len(retriever.ingested_shared) == 1


async def test_directory_recursive_ingest(tmp_path):
    from tools.function_tools import ingest_document

    (tmp_path / "a.txt").write_text("alpha content", encoding="utf-8")
    (tmp_path / "b.md").write_text("# beta", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.rst").write_text("gamma", encoding="utf-8")
    # Unsupported extension — should be ignored by iter_supported_files
    (tmp_path / "ignored.xyz").write_text("nope", encoding="utf-8")

    retriever = _StubRetriever()
    ctx = _ctx_with_retriever(retriever)
    result = await call_tool(ingest_document, ctx, path=str(tmp_path))

    assert "3/3 files" in result
    assert len(retriever.ingested) == 3
    sources = {src for _, src in retriever.ingested}
    assert sources == {"a.txt", "b.md", "c.rst"}


async def test_empty_directory_returns_no_supported_files(tmp_path):
    from tools.function_tools import ingest_document

    retriever = _StubRetriever()
    ctx = _ctx_with_retriever(retriever)
    result = await call_tool(ingest_document, ctx, path=str(tmp_path))

    assert "no supported files" in result.lower()
    assert retriever.ingested == []
