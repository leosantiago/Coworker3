"""Job state model representing the full lifecycle of a user's job."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from models.plan import Plan, TaskStatus, WorkflowDefinition
from utils.id_generator import generate_job_id


class JobStatus(str, Enum):
    """High-level status of a job."""

    INITIALIZED = "initialized"
    PLANNING = "planning"
    IN_PROGRESS = "in_progress"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


class SystemPhase(str, Enum):
    """
    Fixed internal phases of the job state machine.

    These are infrastructure-level phases and are distinct from the
    job-specific domain phases defined in WorkflowDefinition.
    """

    IDLE = "idle"
    PLANNING = "planning"
    AWAITING_PLAN_APPROVAL = "awaiting_plan_approval"
    EXECUTING = "executing"
    AWAITING_TASK_APPROVAL = "awaiting_task_approval"
    COMPLETED = "completed"
    FAILED = "failed"


# Backwards-compatible alias so existing callers using WorkflowPhase still work.
WorkflowPhase = SystemPhase

# Valid phase transitions — only listed targets are allowed from each source phase.
_PHASE_TRANSITIONS: dict[SystemPhase, list[SystemPhase]] = {
    SystemPhase.IDLE: [SystemPhase.PLANNING],
    SystemPhase.PLANNING: [
        SystemPhase.AWAITING_PLAN_APPROVAL,
        SystemPhase.FAILED,
    ],
    SystemPhase.AWAITING_PLAN_APPROVAL: [
        SystemPhase.EXECUTING,
        SystemPhase.PLANNING,
    ],
    SystemPhase.EXECUTING: [
        SystemPhase.AWAITING_TASK_APPROVAL,
        SystemPhase.COMPLETED,
        SystemPhase.FAILED,
    ],
    SystemPhase.AWAITING_TASK_APPROVAL: [
        SystemPhase.EXECUTING,
        SystemPhase.FAILED,
    ],
    SystemPhase.COMPLETED: [],
    SystemPhase.FAILED: [SystemPhase.IDLE],
}


class JobState(BaseModel):
    """
    Complete persisted state of a job session.

    This is the single source of truth for everything that happens during a job:
    the plan, task results, user decisions, produced artifacts, and conversation
    history. It is serialised to JSON and reloaded on session resume.
    """

    job_id: str = Field(default_factory=generate_job_id)
    description: str
    status: JobStatus = JobStatus.INITIALIZED
    workflow_phase: SystemPhase = SystemPhase.IDLE

    # Planning
    plan: Optional[Plan] = None
    current_task_id: Optional[str] = None

    # Dynamic domain phases (job-specific, defined by the Planner)
    workflow_definition: Optional[WorkflowDefinition] = None
    current_domain_phase: Optional[str] = None

    # Progress tracking
    completed_steps: list[str] = Field(default_factory=list)
    user_decisions: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)  # name → file path

    # Conversation history for the Orchestrator (SDK message format)
    conversation_history: list[dict[str, Any]] = Field(default_factory=list)

    # RAG — ChromaDB collection for this job's knowledge base
    chroma_collection_name: Optional[str] = None

    # Skills — names of skills whose bodies are currently loaded into the
    # Orchestrator context. Bodies themselves live on disk (skills/) and are
    # re-hydrated on resume; only the names are persisted here.
    active_skill_names: list[str] = Field(default_factory=list)

    # HITL gate state
    awaiting_hitl_approval: bool = False
    pending_gate_id: Optional[str] = None

    # Manual output state — set when a task cannot be automated and the user
    # must supply the outputs directly before execution can continue.
    awaiting_manual_output: bool = False
    pending_manual_task_id: Optional[str] = None

    # Timestamps
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())

    # ──────────────────────────────────────────────
    # System state machine
    # ──────────────────────────────────────────────

    def transition_to(self, phase: SystemPhase) -> None:
        """
        Move the workflow to a new phase.

        Raises ValueError if the transition is not allowed from the current phase.
        """
        allowed = _PHASE_TRANSITIONS.get(self.workflow_phase, [])
        if phase not in allowed:
            raise ValueError(
                f"Invalid phase transition: {self.workflow_phase.value!r} "
                f"→ {phase.value!r}. "
                f"Allowed: {[p.value for p in allowed]}"
            )
        self.workflow_phase = phase
        self._touch()

    # ──────────────────────────────────────────────
    # Decision recording
    # ──────────────────────────────────────────────

    def record_decision(
        self, task_id: str, decision: str, comment: str = ""
    ) -> None:
        """Append a user decision to the audit trail."""
        self.user_decisions.append(
            {
                "task_id": task_id,
                "decision": decision,
                "comment": comment,
                "timestamp": datetime.now().isoformat(),
            }
        )
        self._touch()

    # ──────────────────────────────────────────────
    # Domain phase management
    # ──────────────────────────────────────────────

    def advance_domain_phase(self) -> Optional[str]:
        """
        Move to the next domain phase in the WorkflowDefinition.

        Returns the new phase name, or None if already at the last phase
        or if no WorkflowDefinition has been set.

        Raises ValueError if current_domain_phase is set but not found in
        the WorkflowDefinition.
        """
        if self.workflow_definition is None:
            return None

        if self.current_domain_phase is None:
            # Start at the first phase
            self.current_domain_phase = self.workflow_definition.phases[0]
            self._touch()
            return self.current_domain_phase

        next_phase = self.workflow_definition.next_phase(self.current_domain_phase)
        if next_phase is None:
            return None  # Already at last phase

        self.current_domain_phase = next_phase
        self._touch()
        return self.current_domain_phase

    def domain_phase_summary(self) -> str:
        """Return a human-readable summary of current domain phase progress."""
        if self.workflow_definition is None:
            return "No domain phases defined for this job."

        phases = self.workflow_definition.phases
        current = self.current_domain_phase or "(not started)"
        lines = []
        for i, p in enumerate(phases):
            if self.current_domain_phase and phases.index(p) < phases.index(self.current_domain_phase):
                marker = "[done]"
            elif p == self.current_domain_phase:
                marker = "[current]"
            else:
                marker = "[pending]"
            lines.append(f"  {i + 1}. {p} {marker}")
        return f"Domain phases (current: {current}):\n" + "\n".join(lines)

    # ──────────────────────────────────────────────
    # Rollback
    # ──────────────────────────────────────────────

    def rollback_to_task(self, task_id: str) -> None:
        """
        Reset all tasks from task_id onwards back to PENDING.

        This also clears the related HITL decisions so those tasks must be
        re-approved when re-executed.
        """
        if self.plan is None:
            raise ValueError("No plan to roll back")

        task = self.plan.get_task(task_id)
        if task is None:
            raise ValueError(f"Task {task_id!r} not found in plan")

        task_ids = [t.id for t in self.plan.tasks]
        target_idx = task_ids.index(task_id)
        tasks_to_reset = set(task_ids[target_idx:])

        # Reset task statuses
        for t in self.plan.tasks[target_idx:]:
            t.status = TaskStatus.PENDING
            t.result = None
            t.artifacts = []

        # Remove completed-step records for reset tasks
        self.completed_steps = [
            s for s in self.completed_steps if s not in tasks_to_reset
        ]

        # Remove HITL decisions for reset tasks
        self.user_decisions = [
            d
            for d in self.user_decisions
            if d.get("task_id") not in tasks_to_reset
        ]

        self.current_task_id = task_id
        self.awaiting_hitl_approval = False
        self.pending_gate_id = None
        self.workflow_phase = SystemPhase.EXECUTING

        # Reset domain phase to whichever phase the rollback target task belongs to
        if self.workflow_definition is not None and task.phase is not None:
            if self.workflow_definition.index_of(task.phase) != -1:
                self.current_domain_phase = task.phase

        self._touch()

    # ──────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────

    def _touch(self) -> None:
        """Update the updated_at timestamp."""
        self.updated_at = datetime.now().isoformat()
