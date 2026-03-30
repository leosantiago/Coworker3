"""Application configuration loaded from environment variables and .env file."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """
    All runtime settings for Coworker3.

    Values are read from environment variables (case-insensitive) and from a
    .env file in the working directory. Copy .env.example to .env and fill in
    your OPENAI_API_KEY before running.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── OpenAI ──────────────────────────────────────────────────────────────
    openai_api_key: str = Field(
        default="",
        description="OpenAI API key (required). Set via OPENAI_API_KEY env var.",
    )
    model: str = Field(
        default="gpt-4o",
        description="LLM model used by all agents.",
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="OpenAI embedding model used by the RAG stack.",
    )

    # ── Storage ─────────────────────────────────────────────────────────────
    sessions_dir: str = Field(
        default="sessions",
        description="Directory where session JSON files are persisted.",
    )
    workspace_dir: str = Field(
        default="workspace",
        description="Sandboxed directory for file_manager tool I/O.",
    )
    output_dir: str = Field(
        default="output",
        description="Directory where generated documents are saved.",
    )

    # ── ChromaDB ────────────────────────────────────────────────────────────
    chroma_persist_dir: str = Field(
        default="chroma_db",
        description="Local directory used by ChromaDB to persist vector data.",
    )
    chroma_collection_prefix: str = Field(
        default="coworker_",
        description="Prefix added to ChromaDB collection names.",
    )

    # ── RAG ─────────────────────────────────────────────────────────────────
    rag_chunk_size: int = Field(
        default=500,
        description="Character count per text chunk during knowledge ingestion.",
    )
    rag_chunk_overlap: int = Field(
        default=50,
        description="Character overlap between consecutive chunks.",
    )
    rag_top_k: int = Field(
        default=5,
        description="Number of most-relevant chunks retrieved per query.",
    )

    # ── Workflow ─────────────────────────────────────────────────────────────
    hitl_enabled: bool = Field(
        default=True,
        description="Enable human-in-the-loop approval gates. Set to False for automated runs.",
    )
    code_execution_timeout: int = Field(
        default=30,
        description="Maximum seconds allowed for code_executor tool runs.",
    )
    max_tool_output_chars: int = Field(
        default=5000,
        description="Tool outputs are truncated to this length before returning to the LLM.",
    )


# Module-level singleton — import this everywhere instead of re-instantiating.
config = Config()
