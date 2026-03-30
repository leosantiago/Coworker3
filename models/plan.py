"""Task and Plan data models representing a structured job decomposition."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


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
