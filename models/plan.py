"""Task and Plan data models representing a structured job decomposition."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class TaskStatus(str, Enum):
    """Lifecycle status of a single task."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


class Task(BaseModel):
    """A single unit of work within a job plan."""

    id: str = Field(description="Short unique identifier, e.g. 'task-1'")
    description: str = Field(description="Clear description of what needs to be done")
    required_inputs: list[str] = Field(
        default_factory=list,
        description="Inputs required before this task can start",
    )
    expected_outputs: list[str] = Field(
        default_factory=list,
        description="Deliverables or artifacts produced by this task",
    )
    recommended_tools: list[str] = Field(
        default_factory=list,
        description=(
            "Suggested tools from: code_executor, file_manager, "
            "document_generator, expert_knowledge"
        ),
    )
    dependencies: list[str] = Field(
        default_factory=list,
        description="IDs of tasks that must complete before this one can start",
    )
    assigned_agent: Optional[str] = Field(
        default=None,
        description="Specialist agent name to handle this task, or null for Orchestrator",
    )
    requires_approval: bool = Field(
        default=True,
        description="Whether human approval is required before executing this task",
    )
    phase: Optional[str] = Field(
        default=None,
        description="Name of the domain phase this task belongs to (e.g. 'Discovery'). "
                    "Must match a phase name in the WorkflowDefinition when one is provided.",
    )
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    result: Optional[str] = None
    artifacts: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    """A structured sequence of tasks that collectively accomplish a job."""

    tasks: list[Task] = Field(
        description="Ordered list of tasks to complete the job, with dependencies"
    )

    def get_task(self, task_id: str) -> Optional[Task]:
        """Return the task with the given ID, or None if not found."""
        return next((t for t in self.tasks if t.id == task_id), None)

    def pending_tasks(self) -> list[Task]:
        """Return all tasks with PENDING status."""
        return [t for t in self.tasks if t.status == TaskStatus.PENDING]

    def completed_tasks(self) -> list[Task]:
        """Return all tasks with COMPLETED status."""
        return [t for t in self.tasks if t.status == TaskStatus.COMPLETED]

    def current_task(self) -> Optional[Task]:
        """Return the next executable task whose dependencies are all completed."""
        completed_ids = {t.id for t in self.completed_tasks()}
        for task in self.pending_tasks():
            if all(dep in completed_ids for dep in task.dependencies):
                return task
        return None

    def is_complete(self) -> bool:
        """Return True when every task has been completed or skipped."""
        return all(
            t.status in (TaskStatus.COMPLETED, TaskStatus.SKIPPED)
            for t in self.tasks
        )


class WorkflowDefinition(BaseModel):
    """
    Job-specific domain phases defined by the Planner.

    Phases are ordered; the job advances through them as tasks complete.
    Each phase name must be unique and non-empty.

    Example:
        phases = ["Discovery", "Analysis", "Implementation", "Review"]
    """

    phases: list[str] = Field(
        description="Ordered list of domain phase names for this job.",
        min_length=1,
    )

    @model_validator(mode="after")
    def _phases_unique_and_nonempty(self) -> "WorkflowDefinition":
        cleaned = [p.strip() for p in self.phases]
        if any(p == "" for p in cleaned):
            raise ValueError("Phase names must be non-empty strings.")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("Phase names must be unique.")
        self.phases = cleaned
        return self

    def index_of(self, phase_name: str) -> int:
        """Return the 0-based index of a phase, or -1 if not found."""
        try:
            return self.phases.index(phase_name)
        except ValueError:
            return -1

    def next_phase(self, current: str) -> Optional[str]:
        """Return the phase after *current*, or None if *current* is the last."""
        idx = self.index_of(current)
        if idx == -1 or idx + 1 >= len(self.phases):
            return None
        return self.phases[idx + 1]


class PlanWithPhases(Plan):
    """
    A Plan that also carries a WorkflowDefinition.

    The Planner returns this when the job warrants domain-specific phases.
    Each Task's *phase* field should name one of the phases in
    *workflow_definition*.
    """

    workflow_definition: WorkflowDefinition = Field(
        description="Ordered domain phases for this job."
    )

    @model_validator(mode="after")
    def _tasks_reference_valid_phases(self) -> "PlanWithPhases":
        valid = set(self.workflow_definition.phases)
        for task in self.tasks:
            if task.phase is not None and task.phase not in valid:
                raise ValueError(
                    f"Task '{task.id}' references unknown phase '{task.phase}'. "
                    f"Valid phases: {sorted(valid)}"
                )
        return self
