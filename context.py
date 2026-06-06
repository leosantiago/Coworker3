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
    from skills.skill_registry import SkillRegistry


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

    # Skills — registry of available procedures (descriptions injected into the
    # prompt every turn) and the currently-loaded skill bodies (name → body).
    skill_registry: Any = field(default=None)  # SkillRegistry
    active_skills: dict[str, str] = field(default_factory=dict)

    # ──────────────────────────────────────────────
    # Convenience helpers
    # ──────────────────────────────────────────────

    def save(self) -> None:
        """Persist the current job state to disk."""
        self.session_manager.save(self.job_state)

    def checkpoint(self, label: str) -> None:
        """Save a named snapshot before a potentially destructive operation."""
        self.session_manager.checkpoint(self.job_state, label)

    # ──────────────────────────────────────────────
    # Skills
    # ──────────────────────────────────────────────

    def activate_skill(self, name: str) -> str:
        """
        Load a skill's body into active context and record it on job_state.

        Returns the skill body. Raises ValueError if the skill is unknown or the
        active-skill cap would be exceeded.
        """
        if self.skill_registry is None:
            raise ValueError("Skills are not enabled for this session.")
        skill = self.skill_registry.get(name)
        if skill is None:
            available = ", ".join(self.skill_registry.names()) or "(none)"
            raise ValueError(f"Unknown skill {name!r}. Available: {available}")
        if name not in self.active_skills:
            cap = self.config.max_active_skills
            if len(self.active_skills) >= cap:
                raise ValueError(
                    f"Cannot load {name!r}: already at the max of {cap} active "
                    f"skills. Unload one first ({', '.join(self.active_skills)})."
                )
        body = skill.load()
        self.active_skills[name] = body
        if name not in self.job_state.active_skill_names:
            self.job_state.active_skill_names.append(name)
        return body

    def deactivate_skill(self, name: str) -> bool:
        """Remove a skill from active context. Returns True if it was loaded."""
        was_active = self.active_skills.pop(name, None) is not None
        if name in self.job_state.active_skill_names:
            self.job_state.active_skill_names.remove(name)
        return was_active

    def rehydrate_skills(self) -> None:
        """
        Reload skill bodies for every name in job_state.active_skill_names.

        Called on session resume so a reloaded job keeps the skills it had
        active. Names that no longer resolve to a skill are dropped.
        """
        if self.skill_registry is None:
            return
        self.active_skills.clear()
        surviving: list[str] = []
        for name in self.job_state.active_skill_names:
            skill = self.skill_registry.get(name)
            if skill is not None:
                self.active_skills[name] = skill.load()
                surviving.append(name)
        self.job_state.active_skill_names = surviving
