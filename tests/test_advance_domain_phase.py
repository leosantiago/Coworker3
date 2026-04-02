"""Unit tests for JobState domain-phase methods."""

from __future__ import annotations

import pytest

from models.job import JobState
from models.plan import Task, PlanWithPhases, WorkflowDefinition, TaskStatus
from tests.conftest import job_state_with_phases


# ─────────────────────────────────────────────────────────────────────────────
# advance_domain_phase
# ─────────────────────────────────────────────────────────────────────────────


def test_advance_returns_none_when_no_definition():
    state = JobState(description="job")
    assert state.advance_domain_phase() is None


def test_first_advance_starts_at_first_phase():
    wd = WorkflowDefinition(phases=["A", "B", "C"])
    state = JobState(description="job")
    state.workflow_definition = wd
    state.current_domain_phase = None  # not yet started
    result = state.advance_domain_phase()
    assert result == "A"
    assert state.current_domain_phase == "A"


def test_advance_moves_through_phases_sequentially():
    wd = WorkflowDefinition(phases=["A", "B", "C"])
    state = JobState(description="job")
    state.workflow_definition = wd
    state.current_domain_phase = "A"
    assert state.advance_domain_phase() == "B"
    assert state.advance_domain_phase() == "C"


def test_advance_past_last_phase_returns_none():
    wd = WorkflowDefinition(phases=["A", "B"])
    state = JobState(description="job")
    state.workflow_definition = wd
    state.current_domain_phase = "B"
    result = state.advance_domain_phase()
    assert result is None
    assert state.current_domain_phase == "B"  # unchanged


def test_advance_updates_updated_at():
    from datetime import datetime
    wd = WorkflowDefinition(phases=["A", "B"])
    state = JobState(description="job")
    state.workflow_definition = wd
    state.current_domain_phase = "A"
    before = state.updated_at
    state.advance_domain_phase()
    assert state.updated_at >= before


# ─────────────────────────────────────────────────────────────────────────────
# domain_phase_summary
# ─────────────────────────────────────────────────────────────────────────────


def test_summary_with_no_definition():
    state = JobState(description="job")
    summary = state.domain_phase_summary()
    assert "No domain phases" in summary


def test_summary_before_start_shows_all_pending():
    wd = WorkflowDefinition(phases=["A", "B", "C"])
    state = JobState(description="job")
    state.workflow_definition = wd
    state.current_domain_phase = None
    summary = state.domain_phase_summary()
    assert "not started" in summary
    assert "[pending]" in summary
    assert "[done]" not in summary
    assert "[current]" not in summary


def test_summary_mid_progress():
    wd = WorkflowDefinition(phases=["A", "B", "C"])
    state = JobState(description="job")
    state.workflow_definition = wd
    state.current_domain_phase = "B"
    summary = state.domain_phase_summary()
    assert "[done]" in summary      # A is done
    assert "[current]" in summary   # B is current
    assert "[pending]" in summary   # C is pending


def test_summary_at_last_phase():
    wd = WorkflowDefinition(phases=["A", "B", "C"])
    state = JobState(description="job")
    state.workflow_definition = wd
    state.current_domain_phase = "C"
    summary = state.domain_phase_summary()
    assert "[current]" in summary
    assert summary.count("[done]") == 2


# ─────────────────────────────────────────────────────────────────────────────
# rollback_to_task resets domain phase
# ─────────────────────────────────────────────────────────────────────────────


def test_rollback_resets_domain_phase_to_task_phase(job_state_with_phases):
    state = job_state_with_phases
    state.current_domain_phase = "Delivery"  # fast-forward to last phase

    # task-1 belongs to "Discovery"
    state.rollback_to_task("task-1")
    assert state.current_domain_phase == "Discovery"


def test_rollback_does_not_change_phase_when_task_has_no_phase():
    wd = WorkflowDefinition(phases=["A", "B"])
    task = Task(id="task-1", description="No phase task", phase=None)
    from models.plan import Plan
    plan = Plan(tasks=[task])
    state = JobState(description="job")
    state.plan = plan
    state.workflow_definition = wd
    state.current_domain_phase = "B"

    state.rollback_to_task("task-1")
    assert state.current_domain_phase == "B"  # unchanged


def test_rollback_raises_for_missing_task(job_state_with_phases):
    with pytest.raises(ValueError, match="not found"):
        job_state_with_phases.rollback_to_task("task-99")


def test_rollback_raises_when_no_plan():
    state = JobState(description="job")
    with pytest.raises(ValueError, match="No plan"):
        state.rollback_to_task("task-1")
