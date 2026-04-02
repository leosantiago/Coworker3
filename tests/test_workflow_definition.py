"""Unit tests for WorkflowDefinition and PlanWithPhases validators."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from models.plan import Task, Plan, PlanWithPhases, WorkflowDefinition


# ─────────────────────────────────────────────────────────────────────────────
# WorkflowDefinition construction
# ─────────────────────────────────────────────────────────────────────────────


def test_valid_phases_accepted():
    wd = WorkflowDefinition(phases=["Discovery", "Analysis", "Delivery"])
    assert wd.phases == ["Discovery", "Analysis", "Delivery"]


def test_single_phase_accepted():
    wd = WorkflowDefinition(phases=["Planning"])
    assert wd.phases == ["Planning"]


def test_phases_are_stripped():
    wd = WorkflowDefinition(phases=["  Discovery  ", " Analysis "])
    assert wd.phases == ["Discovery", "Analysis"]


def test_duplicate_phases_rejected():
    with pytest.raises(ValidationError, match="unique"):
        WorkflowDefinition(phases=["Planning", "Planning"])


def test_empty_phase_name_rejected():
    with pytest.raises(ValidationError, match="non-empty"):
        WorkflowDefinition(phases=["Planning", ""])


def test_whitespace_only_phase_rejected():
    with pytest.raises(ValidationError, match="non-empty"):
        WorkflowDefinition(phases=["Planning", "   "])


def test_empty_phases_list_rejected():
    with pytest.raises(ValidationError):
        WorkflowDefinition(phases=[])


# ─────────────────────────────────────────────────────────────────────────────
# WorkflowDefinition navigation helpers
# ─────────────────────────────────────────────────────────────────────────────


def test_index_of_known_phase():
    wd = WorkflowDefinition(phases=["A", "B", "C"])
    assert wd.index_of("A") == 0
    assert wd.index_of("B") == 1
    assert wd.index_of("C") == 2


def test_index_of_unknown_phase_returns_minus_one():
    wd = WorkflowDefinition(phases=["A", "B"])
    assert wd.index_of("Z") == -1


def test_next_phase_returns_following_phase():
    wd = WorkflowDefinition(phases=["A", "B", "C"])
    assert wd.next_phase("A") == "B"
    assert wd.next_phase("B") == "C"


def test_next_phase_on_last_returns_none():
    wd = WorkflowDefinition(phases=["A", "B", "C"])
    assert wd.next_phase("C") is None


def test_next_phase_on_unknown_returns_none():
    wd = WorkflowDefinition(phases=["A", "B"])
    assert wd.next_phase("Z") is None


# ─────────────────────────────────────────────────────────────────────────────
# PlanWithPhases validation
# ─────────────────────────────────────────────────────────────────────────────


def test_plan_with_phases_valid():
    wd = WorkflowDefinition(phases=["Research", "Build"])
    tasks = [
        Task(id="task-1", description="Do research", phase="Research"),
        Task(id="task-2", description="Build it", phase="Build"),
    ]
    plan = PlanWithPhases(tasks=tasks, workflow_definition=wd)
    assert len(plan.tasks) == 2


def test_plan_with_phases_none_phase_allowed():
    """Tasks with phase=None are valid even when a workflow definition exists."""
    wd = WorkflowDefinition(phases=["Research", "Build"])
    tasks = [Task(id="task-1", description="Misc task", phase=None)]
    plan = PlanWithPhases(tasks=tasks, workflow_definition=wd)
    assert plan.tasks[0].phase is None


def test_plan_with_phases_invalid_phase_rejected():
    wd = WorkflowDefinition(phases=["Research", "Build"])
    tasks = [Task(id="task-1", description="Do something", phase="NonExistent")]
    with pytest.raises(ValidationError, match="unknown phase"):
        PlanWithPhases(tasks=tasks, workflow_definition=wd)


def test_plan_inherits_plan_methods():
    wd = WorkflowDefinition(phases=["A"])
    tasks = [Task(id="task-1", description="Do it", phase="A")]
    plan = PlanWithPhases(tasks=tasks, workflow_definition=wd)
    assert plan.get_task("task-1") is not None
    assert plan.get_task("task-99") is None
    assert not plan.is_complete()
