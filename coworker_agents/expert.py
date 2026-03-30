"""
Expert Agent — RAG-based domain knowledge assistant.

The Expert Agent retrieves relevant context from the job's knowledge base and
uses it to answer domain-specific questions. If the knowledge base is empty it
falls back to the LLM's general knowledge.
"""

from __future__ import annotations

from agents import Agent, Runner

from rag.retriever import Retriever
from utils.logger import get_logger

logger = get_logger(__name__)

_EXPERT_INSTRUCTIONS = """
You are a domain expert assistant. Answer questions accurately and concisely
using the provided context.

When context is provided:
- Base your answer primarily on the retrieved context.
- If the context does not contain enough information, say so and supplement with
  general knowledge, clearly marking what comes from general knowledge.

When no context is provided:
- Answer using your general knowledge and note that no specific knowledge base
  context was available.

Be precise, factual, and helpful.
""".strip()


class ExpertAgent:
    """
    RAG-powered expert that retrieves relevant knowledge before answering.

    Usage:
        expert = ExpertAgent(retriever=retriever, model="gpt-4o")
        chunks = expert.ingest_knowledge("RAG documentation text...", source="docs")
        answer = await expert.answer("How does retrieval work?")
    """

    def __init__(self, retriever: Retriever, model: str = "gpt-4o") -> None:
        self._retriever = retriever
        self._agent = Agent(
            name="Expert",
            instructions=_EXPERT_INSTRUCTIONS,
            model=model,
        )

    # ──────────────────────────────────────────────
    # Knowledge ingestion
    # ──────────────────────────────────────────────

    def ingest_knowledge(self, text: str, source: str = "user") -> int:
        """
        Add text to the knowledge base.

        Args:
            text:   Raw text to chunk, embed, and store.
            source: Label identifying where this knowledge comes from.

        Returns:
            Number of chunks stored.
        """
        return self._retriever.ingest(text, source=source)

    # ──────────────────────────────────────────────
    # Querying
    # ──────────────────────────────────────────────

    async def answer(self, question: str, top_k: int = 5) -> str:
        """
        Retrieve relevant knowledge and generate an expert answer.

        Args:
            question: The question to answer.
            top_k:    Maximum number of knowledge chunks to retrieve.

        Returns:
            A string answer from the expert.
        """
        # Retrieve relevant context from the knowledge base
        docs = self._retriever.retrieve(question, top_k=top_k)

        if docs:
            context_text = "\n\n---\n\n".join(
                f"[Source: {doc.source}]\n{doc.text}" for doc in docs
            )
            prompt = (
                f"Context from knowledge base:\n{context_text}\n\n"
                f"Question: {question}"
            )
            logger.debug("Expert answering with %d retrieved chunks", len(docs))
        else:
            prompt = (
                f"[No knowledge base context available]\n\nQuestion: {question}"
            )
            logger.debug("Expert answering without knowledge base context")

        result = await Runner.run(self._agent, prompt)
        return result.final_output

    def knowledge_base_size(self) -> int:
        """Return the number of chunks currently in the knowledge base."""
        return self._retriever.document_count()
