"""Unit tests for Retriever._chunk and Retriever.ingest / retrieve with mocked dependencies."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from rag.retriever import Retriever


def _make_retriever(chunk_size: int = 100, chunk_overlap: int = 10) -> Retriever:
    """Return a Retriever with mocked embedder and vector store."""
    embedder = MagicMock()
    embedder.embed.return_value = [0.1] * 10
    embedder.embed_batch.return_value = [[0.1] * 10]

    store = MagicMock()
    store.count.return_value = 0

    return Retriever(
        embedding_service=embedder,
        vector_store=store,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


# ─────────────────────────────────────────────────────────────────────────────
# _chunk — edge cases
# ─────────────────────────────────────────────────────────────────────────────


def test_chunk_empty_string_returns_empty_list():
    r = _make_retriever()
    assert r._chunk("") == []


def test_chunk_whitespace_only_returns_empty_list():
    r = _make_retriever()
    assert r._chunk("   \n\t  ") == []


def test_chunk_short_text_returns_single_chunk():
    r = _make_retriever(chunk_size=200)
    text = "Short text that fits in one chunk."
    chunks = r._chunk(text)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_splits_long_text_into_multiple_chunks():
    r = _make_retriever(chunk_size=20, chunk_overlap=0)
    text = "a" * 60
    chunks = r._chunk(text)
    assert len(chunks) > 1


def test_chunk_no_empty_chunks_in_output():
    r = _make_retriever(chunk_size=30, chunk_overlap=5)
    text = "word " * 50
    chunks = r._chunk(text)
    assert all(c.strip() != "" for c in chunks)


def test_chunk_breaks_on_word_boundary():
    r = _make_retriever(chunk_size=20, chunk_overlap=0)
    # "hello world foo bar" — should not cut "world" in half
    text = "hello world foo bar baz qux quux corge grault"
    chunks = r._chunk(text)
    for chunk in chunks:
        # No chunk should start or end mid-word (no leading/trailing partial words
        # from cuts — each chunk should be stripped and not start with a space)
        assert not chunk.startswith(" ")
        assert not chunk.endswith(" ")


def test_chunk_overlap_repeats_content():
    r = _make_retriever(chunk_size=30, chunk_overlap=10)
    # With overlap, some content from the end of chunk N appears in chunk N+1
    text = "word " * 40  # 200 chars
    chunks = r._chunk(text)
    assert len(chunks) >= 2
    # The last few characters of chunk[0] should appear somewhere in chunk[1]
    tail = chunks[0][-5:]
    assert tail in chunks[1]


def test_chunk_total_coverage_of_text():
    """Every word in the original text must appear in at least one chunk."""
    r = _make_retriever(chunk_size=50, chunk_overlap=10)
    words = [f"word{i}" for i in range(30)]
    text = " ".join(words)
    chunks = r._chunk(text)
    combined = " ".join(chunks)
    for word in words:
        assert word in combined


# ─────────────────────────────────────────────────────────────────────────────
# ingest
# ─────────────────────────────────────────────────────────────────────────────


def test_ingest_returns_zero_for_empty_text():
    r = _make_retriever()
    assert r.ingest("") == 0


def test_ingest_returns_chunk_count():
    r = _make_retriever(chunk_size=20, chunk_overlap=0)
    text = "word " * 20  # 100 chars → multiple chunks
    count = r.ingest(text, source="test")
    assert count > 0


def test_ingest_calls_embed_batch():
    r = _make_retriever(chunk_size=200)
    r.ingest("Some text to ingest.", source="test")
    r._embedder.embed_batch.assert_called_once()


def test_ingest_calls_store_add_batch():
    r = _make_retriever(chunk_size=200)
    r.ingest("Some text to ingest.", source="test")
    r._store.add_batch.assert_called_once()


def test_ingest_passes_source_in_metadata():
    r = _make_retriever(chunk_size=200)
    r.ingest("Some text.", source="my-source")
    call_args = r._store.add_batch.call_args
    metadatas = call_args[0][3]  # 4th positional arg
    assert all(m["source"] == "my-source" for m in metadatas)


def test_ingest_does_not_call_store_for_empty_text():
    r = _make_retriever()
    r.ingest("")
    r._store.add_batch.assert_not_called()


# ─────────────────────────────────────────────────────────────────────────────
# retrieve
# ─────────────────────────────────────────────────────────────────────────────


def test_retrieve_returns_empty_when_store_empty():
    r = _make_retriever()
    r._store.count.return_value = 0
    results = r.retrieve("any query")
    assert results == []


def test_retrieve_queries_embedder_and_store():
    r = _make_retriever()
    r._store.count.return_value = 5

    mock_result = MagicMock()
    mock_result.text = "relevant chunk"
    mock_result.metadata = {"source": "doc.txt"}
    mock_result.distance = 0.12
    r._store.search.return_value = [mock_result]

    docs = r.retrieve("some query", top_k=3)

    r._embedder.embed.assert_called_once_with("some query")
    r._store.search.assert_called_once()
    assert len(docs) == 1
    assert docs[0].text == "relevant chunk"
    assert docs[0].source == "doc.txt"
    assert docs[0].score == 0.12


def test_document_count_delegates_to_store():
    r = _make_retriever()
    r._store.count.return_value = 42
    assert r.document_count() == 42


# ─────────────────────────────────────────────────────────────────────────────
# Shared store — cross-job knowledge base
# ─────────────────────────────────────────────────────────────────────────────


def _make_retriever_with_shared(
    chunk_size: int = 100, chunk_overlap: int = 10
) -> Retriever:
    """Retriever with mocked embedder, primary store, and shared store."""
    embedder = MagicMock()
    embedder.embed.return_value = [0.1] * 10
    embedder.embed_batch.return_value = [[0.1] * 10]

    primary = MagicMock()
    primary.count.return_value = 0
    shared = MagicMock()
    shared.count.return_value = 0

    return Retriever(
        embedding_service=embedder,
        vector_store=primary,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        shared_store=shared,
    )


def _stored_doc(text: str, source: str, distance: float):
    """Build a mock StoredDocument-like return value for store.search()."""
    doc = MagicMock()
    doc.text = text
    doc.metadata = {"source": source}
    doc.distance = distance
    return doc


def test_retrieve_returns_empty_when_both_stores_empty():
    r = _make_retriever_with_shared()
    r._store.count.return_value = 0
    r._shared_store.count.return_value = 0
    assert r.retrieve("any query") == []


def test_retrieve_queries_shared_when_primary_empty():
    r = _make_retriever_with_shared()
    r._store.count.return_value = 0
    r._shared_store.count.return_value = 3
    r._shared_store.search.return_value = [_stored_doc("shared text", "global.md", 0.2)]

    docs = r.retrieve("query", top_k=3)

    r._store.search.assert_not_called()
    r._shared_store.search.assert_called_once()
    assert len(docs) == 1
    assert docs[0].source == "global.md"


def test_retrieve_merges_by_ascending_distance():
    r = _make_retriever_with_shared()
    r._store.count.return_value = 2
    r._shared_store.count.return_value = 2
    r._store.search.return_value = [
        _stored_doc("primary-A", "job.md", 0.30),
        _stored_doc("primary-B", "job.md", 0.50),
    ]
    r._shared_store.search.return_value = [
        _stored_doc("shared-A", "global.md", 0.10),
        _stored_doc("shared-B", "global.md", 0.40),
    ]

    docs = r.retrieve("query", top_k=4)

    # Should be sorted by ascending distance regardless of source store
    assert [d.score for d in docs] == [0.10, 0.30, 0.40, 0.50]
    assert [d.source for d in docs] == ["global.md", "job.md", "global.md", "job.md"]


def test_retrieve_respects_top_k_after_merge():
    r = _make_retriever_with_shared()
    r._store.count.return_value = 2
    r._shared_store.count.return_value = 2
    r._store.search.return_value = [
        _stored_doc("primary-A", "job.md", 0.30),
        _stored_doc("primary-B", "job.md", 0.50),
    ]
    r._shared_store.search.return_value = [
        _stored_doc("shared-A", "global.md", 0.10),
        _stored_doc("shared-B", "global.md", 0.40),
    ]

    docs = r.retrieve("query", top_k=2)

    assert len(docs) == 2
    assert [d.score for d in docs] == [0.10, 0.30]


def test_document_count_sums_primary_and_shared():
    r = _make_retriever_with_shared()
    r._store.count.return_value = 7
    r._shared_store.count.return_value = 13
    assert r.document_count() == 20


def test_ingest_writes_only_to_primary_not_shared():
    r = _make_retriever_with_shared(chunk_size=200)
    r.ingest("Some text to ingest.", source="test")
    r._store.add_batch.assert_called_once()
    r._shared_store.add_batch.assert_not_called()
