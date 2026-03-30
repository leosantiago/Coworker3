"""OpenAI embedding service — converts text to dense vector representations."""

from __future__ import annotations

from openai import OpenAI
from utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """
    Wraps the OpenAI embeddings API.

    Usage:
        svc = EmbeddingService(model="text-embedding-3-small")
        vector = svc.embed("What is machine learning?")
        vectors = svc.embed_batch(["text 1", "text 2"])
    """

    def __init__(self, model: str = "text-embedding-3-small") -> None:
        self.model = model
        self._client = OpenAI()

    def embed(self, text: str) -> list[float]:
        """Return the embedding vector for a single text string."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Return embedding vectors for a list of texts.

        Texts are cleaned (whitespace normalised) before sending to the API.
        """
        cleaned = [t.replace("\n", " ").strip() for t in texts]
        response = self._client.embeddings.create(
            input=cleaned,
            model=self.model,
        )
        logger.debug("Embedded %d texts with model %s", len(texts), self.model)
        return [item.embedding for item in response.data]
