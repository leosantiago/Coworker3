"""Unit tests for storage.session_manager.SessionManager."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from models.job import JobState, JobStatus, SystemPhase
from models.plan import Plan, Task, TaskStatus, WorkflowDefinition, PlanWithPhases
from storage.session_manager import SessionManager


@pytest.fixture
def tmp_sessions(tmp_path) -> SessionManager:
    return SessionManager(str(tmp_path / "sessions"))


@pytest.fixture
def basic_state() -> JobState:
    return JobState(description="Test job for session manager")


# ─────────────────────────────────────────────────────────────────────────────
# save / load round-trip
# ─────────────────────────────────────────────────────────────────────────────


def test_save_creates_json_file(tmp_sessions, basic_state):
    path = tmp_sessions.save(basic_state)
    assert path.exists()
    assert path.suffix == ".json"


def test_save_filename_matches_job_id(tmp_sessions, basic_state):
    path = tmp_sessions.save(basic_state)
    assert path.stem == basic_state.job_id


def test_load_returns_equivalent_state(tmp_sessions, basic_state):
    tmp_sessions.save(basic_state)
    loaded = tmp_sessions.load(basic_state.job_id)
    assert loaded is not None
    assert loaded.job_id == basic_state.job_id
    assert loaded.description == basic_state.description


def test_load_returns_none_for_missing_id(tmp_sessions):
    assert tmp_sessions.load("job-999") is None


def test_round_trip_preserves_status(tmp_sessions, basic_state):
    basic_state.status = JobStatus.IN_PROGRESS
    tmp_sessions.save(basic_state)
    loaded = tmp_sessions.load(basic_state.job_id)
    assert loaded.status == JobStatus.IN_PROGRESS


def test_round_trip_preserves_workflow_phase(tmp_sessions, basic_state):
    basic_state.workflow_phase = SystemPhase.EXECUTING
    tmp_sessions.save(basic_state)
    loaded = tmp_sessions.load(basic_state.job_id)
    assert loaded.workflow_phase == SystemPhase.EXECUTING


def test_round_trip_preserves_plan(tmp_sessions, basic_state):
    basic_state.plan = Plan(tasks=[
        Task(id="task-1", description="Do something", requires_approval=False)
    ])
    tmp_sessions.save(basic_state)
    loaded = tmp_sessions.load(basic_state.job_id)
    assert loaded.plan is not None
    assert len(loaded.plan.tasks) == 1
    assert loaded.plan.tasks[0].id == "task-1"


def test_round_trip_preserves_workflow_definition(tmp_sessions, basic_state):
    wd = WorkflowDefinition(phases=["Research", "Build", "Deliver"])
    basic_state.workflow_definition = wd
    basic_state.current_domain_phase = "Build"
    tmp_sessions.save(basic_state)
    loaded = tmp_sessions.load(basic_state.job_id)
    assert loaded.workflow_definition.phases == ["Research", "Build", "Deliver"]
    assert loaded.current_domain_phase == "Build"


def test_round_trip_preserves_user_decisions(tmp_sessions, basic_state):
    basic_state.record_decision("task-1", "approved", "looks good")
    tmp_sessions.save(basic_state)
    loaded = tmp_sessions.load(basic_state.job_id)
    assert len(loaded.user_decisions) == 1
    assert loaded.user_decisions[0]["decision"] == "approved"


def test_round_trip_preserves_artifacts(tmp_sessions, basic_state):
    basic_state.artifacts["report.md"] = "/output/report.md"
    tmp_sessions.save(basic_state)
    loaded = tmp_sessions.load(basic_state.job_id)
    assert loaded.artifacts["report.md"] == "/output/report.md"


def test_save_overwrites_on_second_save(tmp_sessions, basic_state):
    tmp_sessions.save(basic_state)
    basic_state.status = JobStatus.COMPLETED
    tmp_sessions.save(basic_state)
    loaded = tmp_sessions.load(basic_state.job_id)
    assert loaded.status == JobStatus.COMPLETED


# ─────────────────────────────────────────────────────────────────────────────
# list_sessions
# ─────────────────────────────────────────────────────────────────────────────


def test_list_sessions_empty(tmp_sessions):
    assert tmp_sessions.list_sessions() == []


def test_list_sessions_returns_saved_sessions(tmp_sessions):
    s1 = JobState(description="Job one")
    s2 = JobState(description="Job two")
    tmp_sessions.save(s1)
    tmp_sessions.save(s2)
    sessions = tmp_sessions.list_sessions()
    job_ids = {s["job_id"] for s in sessions}
    assert s1.job_id in job_ids
    assert s2.job_id in job_ids


def test_list_sessions_excludes_checkpoints(tmp_sessions, basic_state):
    tmp_sessions.save(basic_state)
    tmp_sessions.checkpoint(basic_state, "before_test")
    sessions = tmp_sessions.list_sessions()
    assert len(sessions) == 1


def test_list_sessions_summary_fields(tmp_sessions, basic_state):
    tmp_sessions.save(basic_state)
    sessions = tmp_sessions.list_sessions()
    entry = sessions[0]
    assert "job_id" in entry
    assert "description" in entry
    assert "status" in entry
    assert "updated_at" in entry


def test_list_sessions_skips_corrupt_file(tmp_sessions, basic_state):
    tmp_sessions.save(basic_state)
    # Write a corrupt JSON file alongside the valid session
    corrupt = tmp_sessions.sessions_dir / "job-corrupt.json"
    corrupt.write_text("not valid json", encoding="utf-8")
    sessions = tmp_sessions.list_sessions()
    # Should still return the valid session without raising
    assert any(s["job_id"] == basic_state.job_id for s in sessions)


# ─────────────────────────────────────────────────────────────────────────────
# checkpoint / load_checkpoint
# ─────────────────────────────────────────────────────────────────────────────


def test_checkpoint_creates_labelled_file(tmp_sessions, basic_state):
    path = tmp_sessions.checkpoint(basic_state, "pre_rollback")
    assert path.exists()
    assert f"{basic_state.job_id}_pre_rollback" in path.stem


def test_checkpoint_does_not_overwrite_main_file(tmp_sessions, basic_state):
    tmp_sessions.save(basic_state)
    tmp_sessions.checkpoint(basic_state, "snap")
    files = list(tmp_sessions.sessions_dir.glob("*.json"))
    assert len(files) == 2


def test_load_checkpoint_restores_state(tmp_sessions, basic_state):
    basic_state.status = JobStatus.IN_PROGRESS
    tmp_sessions.checkpoint(basic_state, "mid_job")
    basic_state.status = JobStatus.COMPLETED
    tmp_sessions.save(basic_state)

    restored = tmp_sessions.load_checkpoint(basic_state.job_id, "mid_job")
    assert restored is not None
    assert restored.status == JobStatus.IN_PROGRESS


def test_load_checkpoint_returns_none_when_missing(tmp_sessions, basic_state):
    assert tmp_sessions.load_checkpoint(basic_state.job_id, "nonexistent") is None


def test_checkpoint_label_spaces_replaced_with_underscores(tmp_sessions, basic_state):
    path = tmp_sessions.checkpoint(basic_state, "before rollback")
    assert "before_rollback" in path.stem


def test_list_checkpoints_returns_all_snapshots(tmp_sessions, basic_state):
    tmp_sessions.checkpoint(basic_state, "snap1")
    tmp_sessions.checkpoint(basic_state, "snap2")
    checkpoints = tmp_sessions.list_checkpoints(basic_state.job_id)
    labels = {c["label"] for c in checkpoints}
    assert "snap1" in labels
    assert "snap2" in labels
