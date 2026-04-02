"""Unit tests for JobState state machine, decision recording, and _touch."""

from __future__ import annotations

import time

import pytest

from models.job import JobState, SystemPhase, JobStatus


# ─────────────────────────────────────────────────────────────────────────────
# transition_to — valid paths
# ─────────────────────────────────────────────────────────────────────────────


def test_idle_to_planning():
    state = JobState(description="job")
    state.transition_to(SystemPhase.PLANNING)
    assert state.workflow_phase == SystemPhase.PLANNING


def test_planning_to_awaiting_plan_approval():
    state = JobState(description="job")
    state.workflow_phase = SystemPhase.PLANNING
    state.transition_to(SystemPhase.AWAITING_PLAN_APPROVAL)
    assert state.workflow_phase == SystemPhase.AWAITING_PLAN_APPROVAL


def test_planning_to_failed():
    state = JobState(description="job")
    state.workflow_phase = SystemPhase.PLANNING
    state.transition_to(SystemPhase.FAILED)
    assert state.workflow_phase == SystemPhase.FAILED


def test_awaiting_plan_approval_to_executing():
    state = JobState(description="job")
    state.workflow_phase = SystemPhase.AWAITING_PLAN_APPROVAL
    state.transition_to(SystemPhase.EXECUTING)
    assert state.workflow_phase == SystemPhase.EXECUTING


def test_awaiting_plan_approval_back_to_planning():
    state = JobState(description="job")
    state.workflow_phase = SystemPhase.AWAITING_PLAN_APPROVAL
    state.transition_to(SystemPhase.PLANNING)
    assert state.workflow_phase == SystemPhase.PLANNING


def test_executing_to_awaiting_task_approval():
    state = JobState(description="job")
    state.workflow_phase = SystemPhase.EXECUTING
    state.transition_to(SystemPhase.AWAITING_TASK_APPROVAL)
    assert state.workflow_phase == SystemPhase.AWAITING_TASK_APPROVAL


def test_executing_to_completed():
    state = JobState(description="job")
    state.workflow_phase = SystemPhase.EXECUTING
    state.transition_to(SystemPhase.COMPLETED)
    assert state.workflow_phase == SystemPhase.COMPLETED


def test_executing_to_failed():
    state = JobState(description="job")
    state.workflow_phase = SystemPhase.EXECUTING
    state.transition_to(SystemPhase.FAILED)
    assert state.workflow_phase == SystemPhase.FAILED


def test_awaiting_task_approval_to_executing():
    state = JobState(description="job")
    state.workflow_phase = SystemPhase.AWAITING_TASK_APPROVAL
    state.transition_to(SystemPhase.EXECUTING)
    assert state.workflow_phase == SystemPhase.EXECUTING


def test_failed_to_idle():
    state = JobState(description="job")
    state.workflow_phase = SystemPhase.FAILED
    state.transition_to(SystemPhase.IDLE)
    assert state.workflow_phase == SystemPhase.IDLE


# ─────────────────────────────────────────────────────────────────────────────
# transition_to — invalid paths
# ─────────────────────────────────────────────────────────────────────────────


def test_idle_to_executing_raises():
    state = JobState(description="job")
    with pytest.raises(ValueError, match="Invalid phase transition"):
        state.transition_to(SystemPhase.EXECUTING)


def test_idle_to_completed_raises():
    state = JobState(description="job")
    with pytest.raises(ValueError, match="Invalid phase transition"):
        state.transition_to(SystemPhase.COMPLETED)


def test_completed_to_anything_raises():
    state = JobState(description="job")
    state.workflow_phase = SystemPhase.COMPLETED
    with pytest.raises(ValueError):
        state.transition_to(SystemPhase.EXECUTING)


def test_error_message_lists_allowed_transitions():
    state = JobState(description="job")
    with pytest.raises(ValueError) as exc_info:
        state.transition_to(SystemPhase.COMPLETED)
    assert "planning" in str(exc_info.value)  # allowed transition listed


# ─────────────────────────────────────────────────────────────────────────────
# record_decision
# ─────────────────────────────────────────────────────────────────────────────


def test_record_decision_appends_entry():
    state = JobState(description="job")
    state.record_decision("task-1", "approved", "looks good")
    assert len(state.user_decisions) == 1


def test_record_decision_stores_all_fields():
    state = JobState(description="job")
    state.record_decision("task-2", "rejected", "too risky")
    d = state.user_decisions[0]
    assert d["task_id"] == "task-2"
    assert d["decision"] == "rejected"
    assert d["comment"] == "too risky"
    assert "timestamp" in d


def test_record_decision_multiple_entries_in_order():
    state = JobState(description="job")
    state.record_decision("task-1", "approved")
    state.record_decision("task-2", "rejected", "not ready")
    assert len(state.user_decisions) == 2
    assert state.user_decisions[0]["task_id"] == "task-1"
    assert state.user_decisions[1]["task_id"] == "task-2"


def test_record_decision_empty_comment_allowed():
    state = JobState(description="job")
    state.record_decision("task-1", "approved")
    assert state.user_decisions[0]["comment"] == ""


def test_record_decision_updates_updated_at():
    state = JobState(description="job")
    before = state.updated_at
    state.record_decision("task-1", "approved")
    assert state.updated_at >= before


# ─────────────────────────────────────────────────────────────────────────────
# _touch
# ─────────────────────────────────────────────────────────────────────────────


def test_touch_updates_updated_at():
    state = JobState(description="job")
    before = state.updated_at
    state._touch()
    assert state.updated_at >= before


def test_touch_does_not_change_created_at():
    state = JobState(description="job")
    created = state.created_at
    state._touch()
    assert state.created_at == created


def test_transition_to_updates_updated_at():
    state = JobState(description="job")
    before = state.updated_at
    state.transition_to(SystemPhase.PLANNING)
    assert state.updated_at >= before
