"""Retriever — ingests text into the vector store and retrieves relevant chunks."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from rag.embeddings import EmbeddingService
from rag.vector_store import ChromaVectorStore
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Document:
    """A retrieved document chunk with its source metadata."""

    text: str
    source: str
    score: float  # lower distance = more relevant (cosine distance)


class Retriever:
    """
    End-to-end RAG pipeline: chunk → embed → store → retrieve.

    A Retriever owns one primary store (the per-job collection) and may also be
    given an optional `shared_store` (the cross-job collection). Ingestion always
    writes to the primary store; retrieval queries both and merges results by
    ascending cosine distance before taking the top_k.

    Usage:
        retriever = Retriever(embedding_service, vector_store, chunk_size=500, overlap=50)
        count = retriever.ingest("Long document text...", source="user-manual.pdf")
        docs = retriever.retrieve("What is the return policy?", top_k=5)
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: ChromaVectorStore,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        shared_store: ChromaVectorStore | None = None,
    ) -> None:
        self._embedder = embedding_service
        self._store = vector_store
        self._shared_store = shared_store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ──────────────────────────────────────────────
    # Ingestion
    # ──────────────────────────────────────────────

    def ingest(self, text: str, source: str = "unknown") -> int:
        """
        Chunk the text, embed each chunk, and store them in the primary (per-job) store.

        Returns the number of chunks added.
        """
        return self._ingest_to(self._store, text, source, scope="job")

    def ingest_shared(self, text: str, source: str = "unknown") -> int:
        """
        Chunk, embed, and store in the SHARED (cross-job) store.

        Raises RuntimeError if this Retriever was constructed without a shared_store.
        Returns the number of chunks added.
        """
        if self._shared_store is None:
            raise RuntimeError(
                "Retriever has no shared_store; cannot ingest to the global KB."
            )
        return self._ingest_to(self._shared_store, text, source, scope="shared")

    def _ingest_to(
        self,
        store: ChromaVectorStore,
        text: str,
        source: str,
        scope: str,
    ) -> int:
        chunks = self._chunk(text)
        if not chunks:
            return 0

        doc_ids = [str(uuid.uuid4()) for _ in chunks]
        embeddings = self._embedder.embed_batch(chunks)
        metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]

        store.add_batch(doc_ids, chunks, embeddings, metadatas)
        logger.info(
            "Ingested %d chunks from source %r into %s store",
            len(chunks),
            source,
            scope,
        )
        return len(chunks)

    # ──────────────────────────────────────────────
    # Retrieval
    # ──────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 5) -> list[Document]:
        """
        Embed the query and return the most relevant stored chunks.

        Queries the primary store and, if configured, the shared store; merges
        both result sets by ascending distance and returns the top_k overall.
        Returns an empty list if both knowledge bases are empty.
        """
        primary_count = self._store.count()
        shared_count = self._shared_store.count() if self._shared_store else 0
        if primary_count + shared_count == 0:
            return []

        query_embedding = self._embedder.embed(query)
        results = []
        if primary_count > 0:
            results.extend(self._store.search(query_embedding, top_k=top_k))
        if self._shared_store and shared_count > 0:
            results.extend(self._shared_store.search(query_embedding, top_k=top_k))

        results.sort(key=lambda r: r.distance)
        return [
            Document(text=r.text, source=r.metadata.get("source", ""), score=r.distance)
            for r in results[:top_k]
        ]

    def document_count(self) -> int:
        """Return the total number of stored chunks across primary and shared."""
        shared = self._shared_store.count() if self._shared_store else 0
        return self._store.count() + shared

    # ──────────────────────────────────────────────
    # Text chunking
    # ──────────────────────────────────────────────

    def _chunk(self, text: str) -> list[str]:
        """
        Split text into overlapping fixed-size chunks.

        Chunks are split on whitespace boundaries when possible to avoid
        cutting words mid-token.
        """
        text = text.strip()
        if not text:
            return []

        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]

            # Try to break on a word boundary if we are not at the end
            if end < len(text):
                last_space = chunk.rfind(" ")
                if last_space > self.chunk_size // 2:
                    chunk = chunk[:last_space]
                    end = start + last_space

            chunks.append(chunk.strip())
            start = end - self.chunk_overlap

        return [c for c in chunks if c]
