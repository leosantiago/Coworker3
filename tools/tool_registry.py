"""
Tool registry — tracks which tools are implemented and provides graceful
fallback instructions for tools that are not yet available.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ToolDefinition:
    """
    Metadata for a single tool.

    Attributes:
        name:            Unique tool identifier used in function_tools.py.
        description:     One-line description shown in the Orchestrator's tool list.
        is_implemented:  False until the tool class and function_tool wrapper exist.
        manual_steps:    Human-readable instructions for performing the task manually
                         when is_implemented=False.
    """

    name: str
    description: str
    is_implemented: bool
    manual_steps: str = ""


class ToolRegistry:
    """Registry of all tools in the system with availability tracking."""

    def __init__(self, definitions: list[ToolDefinition]) -> None:
        self._tools: dict[str, ToolDefinition] = {d.name: d for d in definitions}

    def get(self, name: str) -> Optional[ToolDefinition]:
        """Return the ToolDefinition for a given name, or None."""
        return self._tools.get(name)

    def is_available(self, name: str) -> bool:
        """Return True if the tool is implemented and ready to use."""
        tool = self._tools.get(name)
        return tool is not None and tool.is_implemented

    def get_manual_steps(self, name: str) -> str:
        """Return manual steps for a tool, or a generic fallback message."""
        tool = self._tools.get(name)
        if tool and tool.manual_steps:
            return tool.manual_steps
        return f"No manual steps available for tool '{name}'."

    def unavailable_message(self, name: str) -> str:
        """Format a standard 'tool not implemented' message for the LLM."""
        steps = self.get_manual_steps(name)
        return (
            f"[Tool Unavailable: {name}]\n"
            f"This tool is not yet implemented. Here is how to perform this "
            f"step manually:\n{steps}"
        )

    def list_all(self) -> list[dict]:
        """Return a summary list of all registered tools."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "implemented": t.is_implemented,
            }
            for t in self._tools.values()
        ]


# ─────────────────────────────────────────────────────────────────────────────
# Global registry — add new tools here first, flip is_implemented when ready.
# ─────────────────────────────────────────────────────────────────────────────

TOOL_REGISTRY = ToolRegistry(
    [
        ToolDefinition(
            name="execute_python_code",
            description="Execute Python code in a sandboxed subprocess and capture output.",
            is_implemented=True,
        ),
        ToolDefinition(
            name="read_file",
            description="Read the contents of a file from the workspace directory.",
            is_implemented=True,
        ),
        ToolDefinition(
            name="write_file",
            description="Write content to a file in the workspace directory.",
            is_implemented=True,
        ),
        ToolDefinition(
            name="generate_document",
            description="Create a Markdown document and save it to the output directory.",
            is_implemented=True,
        ),
        ToolDefinition(
            name="ingest_knowledge",
            description="Add text to the job's RAG knowledge base for later retrieval.",
            is_implemented=True,
        ),
        ToolDefinition(
            name="ingest_document",
            description=(
                "Load a file or directory from disk into the job's KB or the "
                "shared cross-job KB. Supports .txt/.md/.rst/.pdf/.docx."
            ),
            is_implemented=True,
        ),
        ToolDefinition(
            name="get_expert_answer",
            description="Query the Expert Agent for domain-specific knowledge.",
            is_implemented=True,
        ),
        ToolDefinition(
            name="list_workspace_files",
            description="List all files currently in the workspace directory.",
            is_implemented=True,
        ),
        # ── Placeholder tools — not yet implemented ──────────────────────────
        ToolDefinition(
            name="call_api",
            description="Make an HTTP request to an external API.",
            is_implemented=False,
            manual_steps=(
                "1. Identify the API endpoint and required authentication.\n"
                "2. Use curl or a REST client to send the request.\n"
                "3. Provide the response JSON back to the assistant to continue."
            ),
        ),
        ToolDefinition(
            name="run_simulation",
            description="Run a domain-specific simulation or model.",
            is_implemented=False,
            manual_steps=(
                "1. Set up the simulation environment manually.\n"
                "2. Run the simulation with the required parameters.\n"
                "3. Export results to a file and share the file path to continue."
            ),
        ),
    ]
)
