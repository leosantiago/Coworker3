"""ChromaDB-backed persistent vector store."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import chromadb
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class StoredDocument:
    """A document returned from a similarity search."""

    doc_id: str
    text: str
    metadata: dict
    distance: float


class ChromaVectorStore:
    """
    Persistent vector store backed by ChromaDB.

    Each job gets its own collection so knowledge bases are isolated across jobs.
    The data survives process restarts because ChromaDB writes to disk.

    Usage:
        store = ChromaVectorStore("coworker_abc123", persist_directory="chroma_db")
        store.add("doc-1", "Some text", embedding_vector, {"source": "manual"})
        results = store.search(query_vector, top_k=5)
    """

    def __init__(self, collection_name: str, persist_directory: str = "chroma_db") -> None:
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.debug(
            "ChromaVectorStore ready: collection=%s, dir=%s",
            collection_name,
            persist_directory,
        )

    # ──────────────────────────────────────────────
    # Write
    # ──────────────────────────────────────────────

    def add(
        self,
        doc_id: str,
        text: str,
        embedding: list[float],
        metadata: Optional[dict] = None,
    ) -> None:
        """Insert or overwrite a single document."""
        self._collection.upsert(
            ids=[doc_id],
            documents=[text],
            embeddings=[embedding],
            metadatas=[metadata or {}],
        )
        logger.debug("Added document %s to collection %s", doc_id, self.collection_name)

    def add_batch(
        self,
        doc_ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: Optional[list[dict]] = None,
    ) -> None:
        """Insert or overwrite multiple documents in a single call."""
        self._collection.upsert(
            ids=doc_ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas or [{} for _ in doc_ids],
        )
        logger.debug(
            "Batch-added %d documents to collection %s", len(doc_ids), self.collection_name
        )

    # ──────────────────────────────────────────────
    # Read
    # ──────────────────────────────────────────────

    def search(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[StoredDocument]:
        """Return the top-k most similar documents to the query embedding."""
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        documents = []
        for i, doc_id in enumerate(results["ids"][0]):
            documents.append(
                StoredDocument(
                    doc_id=doc_id,
                    text=results["documents"][0][i],
                    metadata=results["metadatas"][0][i],
                    distance=results["distances"][0][i],
                )
            )
        return documents

    def count(self) -> int:
        """Return the number of documents in the collection."""
        return self._collection.count()

    def list_sources(self) -> dict[str, int]:
        """Return a mapping of source name → chunk count for this collection."""
        if self._collection.count() == 0:
            return {}
        result = self._collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for metadata in result["metadatas"]:
            source = (metadata or {}).get("source", "<unknown>")
            counts[source] = counts.get(source, 0) + 1
        return counts

    # ──────────────────────────────────────────────
    # Admin
    # ──────────────────────────────────────────────

    def delete_collection(self) -> None:
        """Permanently delete this collection from ChromaDB."""
        self._client.delete_collection(self.collection_name)
        logger.info("Deleted collection: %s", self.collection_name)
