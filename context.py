"""
CoworkerContext — the shared state object threaded through all agent tool calls.

Every @function_tool receives a RunContextWrapper[CoworkerContext] as its first
argument. This gives tools access to job state, storage, RAG, and tool
implementations without needing global state or dependency injection at the
function level.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from config import Config
from models.job import JobState, WorkflowPhase
from models.hitl import HitlGate
from rag.retriever import Retriever
from storage.session_manager import SessionManager
from tools.code_executor import CodeExecutorTool
from tools.document_generator import DocumentGeneratorTool
from tools.file_manager import FileManagerTool

if TYPE_CHECKING:
    from coworker_agents.expert import ExpertAgent
    from coworker_agents.planner import PlannerAgent


@dataclass
class CoworkerContext:
    """
    All runtime dependencies and mutable state accessible to agent tools.

    This object is created once per session in main.py and passed to
    Runner.run(..., context=ctx). The SDK threads it through every tool call
    via RunContextWrapper.context.

    Attributes:
        config:             Application settings.
        job_state:          Current persisted job state (mutated in-place by tools).
        session_manager:    Handles JSON serialisation of job_state.
        retriever:          RAG pipeline for the current job's knowledge base.
        code_executor:      Code execution tool instance.
        file_manager:       File I/O tool instance.
        doc_generator:      Document generation tool instance.
        planner:            PlannerAgent instance (injected after creation).
        expert:             ExpertAgent instance (injected after creation).
        pending_gate:       The active HITL gate, if any.
        conversation_history: SDK message list carried across turns.
    """

    config: Config
    job_state: JobState
    session_manager: SessionManager
    retriever: Retriever
    code_executor: CodeExecutorTool
    file_manager: FileManagerTool
    doc_generator: DocumentGeneratorTool

    # Injected after agent construction to avoid circular dependencies
    planner: Any = field(default=None)   # PlannerAgent
    expert: Any = field(default=None)    # ExpertAgent

    # HITL gate currently awaiting user response
    pending_gate: HitlGate | None = field(default=None)

    # SDK conversation message list — passed to Runner.run() each turn
    conversation_history: list[dict[str, Any]] = field(default_factory=list)

    # ──────────────────────────────────────────────
    # Convenience helpers
    # ──────────────────────────────────────────────

    def save(self) -> None:
        """Persist the current job state to disk."""
        self.session_manager.save(self.job_state)

    def checkpoint(self, label: str) -> None:
        """Save a named snapshot before a potentially destructive operation."""
        self.session_manager.checkpoint(self.job_state, label)
