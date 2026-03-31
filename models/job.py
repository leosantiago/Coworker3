"""Job state model representing the full lifecycle of a user's job."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from models.plan import Plan, TaskStatus
from utils.id_generator import generate_job_id


class JobStatus(str, Enum):
    """High-level status of a job."""

    INITIALIZED = "initialized"
    PLANNING = "planning"
    IN_PROGRESS = "in_progress"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


class WorkflowPhase(str, Enum):
    """Fine-grained phase within the job workflow state machine."""

    IDLE = "idle"
    PLANNING = "planning"
    AWAITING_PLAN_APPROVAL = "awaiting_plan_approval"
    EXECUTING = "executing"
    AWAITING_TASK_APPROVAL = "awaiting_task_approval"
    COMPLETED = "completed"
    FAILED = "failed"


# Valid phase transitions — only listed targets are allowed from each source phase.
_PHASE_TRANSITIONS: dict[WorkflowPhase, list[WorkflowPhase]] = {
    WorkflowPhase.IDLE: [WorkflowPhase.PLANNING],
    WorkflowPhase.PLANNING: [
        WorkflowPhase.AWAITING_PLAN_APPROVAL,
        WorkflowPhase.FAILED,
    ],
    WorkflowPhase.AWAITING_PLAN_APPROVAL: [
        WorkflowPhase.EXECUTING,
        WorkflowPhase.PLANNING,
    ],
    WorkflowPhase.EXECUTING: [
        WorkflowPhase.AWAITING_TASK_APPROVAL,
        WorkflowPhase.COMPLETED,
        WorkflowPhase.FAILED,
    ],
    WorkflowPhase.AWAITING_TASK_APPROVAL: [
        WorkflowPhase.EXECUTING,
        WorkflowPhase.FAILED,
    ],
    WorkflowPhase.COMPLETED: [],
    WorkflowPhase.FAILED: [WorkflowPhase.IDLE],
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
    workflow_phase: WorkflowPhase = WorkflowPhase.IDLE

    # Planning
    plan: Optional[Plan] = None
    current_task_id: Optional[str] = None

    # Progress tracking
    completed_steps: list[str] = Field(default_factory=list)
    user_decisions: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)  # name → file path

    # Conversation history for the Orchestrator (SDK message format)
    conversation_history: list[dict[str, Any]] = Field(default_factory=list)

    # RAG — ChromaDB collection for this job's knowledge base
    chroma_collection_name: Optional[str] = None

    # HITL gate state
    awaiting_hitl_approval: bool = False
    pending_gate_id: Optional[str] = None

    # Timestamps
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())

    # ──────────────────────────────────────────────
    # State machine
    # ──────────────────────────────────────────────

    def transition_to(self, phase: WorkflowPhase) -> None:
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
        self.workflow_phase = WorkflowPhase.EXECUTING
        self._touch()

    # ──────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────

    def _touch(self) -> None:
        """Update the updated_at timestamp."""
        self.updated_at = datetime.now().isoformat()
