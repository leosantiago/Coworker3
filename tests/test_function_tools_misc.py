"""
Unit tests for function_tools not covered by other test modules:
  - get_job_status (with/without domain phases)
  - mark_task_complete (happy path)
  - advance_phase
"""

from __future__ import annotations

from models.job import JobState, SystemPhase, JobStatus
from models.plan import Task, Plan, TaskStatus, WorkflowDefinition, PlanWithPhases
from tests.conftest import make_run_context, call_tool


def _state_with_plan(*tasks) -> JobState:
    state = JobState(description="test job")
    state.plan = Plan(tasks=list(tasks))
    return state


def _task(task_id: str, phase: str | None = None, **kwargs) -> Task:
    return Task(id=task_id, description=f"Task {task_id}", phase=phase, **kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# get_job_status
# ─────────────────────────────────────────────────────────────────────────────


async def test_get_job_status_no_plan():
    from tools.function_tools import get_job_status

    state = JobState(description="My test job")
    ctx = make_run_context(state)
    result = await call_tool(get_job_status, ctx)

    assert "My test job" in result
    assert "no plan" in result.lower()


async def test_get_job_status_with_plan_shows_progress():
    from tools.function_tools import get_job_status

    state = _state_with_plan(
        _task("task-1"), _task("task-2"), _task("task-3")
    )
    state.plan.tasks[0].status = TaskStatus.COMPLETED
    ctx = make_run_context(state)
    result = await call_tool(get_job_status, ctx)

    assert "1/3" in result
    assert "task-1" in result
    assert "task-2" in result


async def test_get_job_status_shows_system_phase():
    from tools.function_tools import get_job_status

    state = _state_with_plan(_task("task-1"))
    state.workflow_phase = SystemPhase.EXECUTING
    ctx = make_run_context(state)
    result = await call_tool(get_job_status, ctx)

    assert "executing" in result


async def test_get_job_status_includes_domain_phase_summary():
    from tools.function_tools import get_job_status

    wd = WorkflowDefinition(phases=["Discovery", "Delivery"])
    state = _state_with_plan(_task("task-1", phase="Discovery"))
    state.workflow_definition = wd
    state.current_domain_phase = "Discovery"
    ctx = make_run_context(state)
    result = await call_tool(get_job_status, ctx)

    assert "Discovery" in result
    assert "Delivery" in result
    assert "[current]" in result


async def test_get_job_status_no_domain_phases_omits_phase_block():
    from tools.function_tools import get_job_status

    state = _state_with_plan(_task("task-1"))
    state.workflow_definition = None
    ctx = make_run_context(state)
    result = await call_tool(get_job_status, ctx)

    assert "[current]" not in result
    assert "[pending]" not in result


async def test_get_job_status_shows_phase_tag_per_task():
    from tools.function_tools import get_job_status

    wd = WorkflowDefinition(phases=["Alpha", "Beta"])
    state = _state_with_plan(
        _task("task-1", phase="Alpha"),
        _task("task-2", phase="Beta"),
    )
    state.workflow_definition = wd
    state.current_domain_phase = "Alpha"
    ctx = make_run_context(state)
    result = await call_tool(get_job_status, ctx)

    assert "[Alpha]" in result
    assert "[Beta]" in result


# ─────────────────────────────────────────────────────────────────────────────
# mark_task_complete — happy path
# ─────────────────────────────────────────────────────────────────────────────


async def test_mark_task_complete_sets_status_to_completed():
    from tools.function_tools import mark_task_complete

    state = _state_with_plan(_task("task-1", requires_approval=False))
    ctx = make_run_context(state)
    await call_tool(mark_task_complete, ctx, task_id="task-1",
                    result_summary="All done.")

    assert state.plan.tasks[0].status == TaskStatus.COMPLETED


async def test_mark_task_complete_stores_result():
    from tools.function_tools import mark_task_complete

    state = _state_with_plan(_task("task-1", requires_approval=False))
    ctx = make_run_context(state)
    await call_tool(mark_task_complete, ctx, task_id="task-1",
                    result_summary="Output was produced.")

    assert state.plan.tasks[0].result == "Output was produced."


async def test_mark_task_complete_appends_to_completed_steps():
    from tools.function_tools import mark_task_complete

    state = _state_with_plan(_task("task-1", requires_approval=False))
    ctx = make_run_context(state)
    await call_tool(mark_task_complete, ctx, task_id="task-1",
                    result_summary="Done.")

    assert "task-1" in state.completed_steps


async def test_mark_task_complete_requires_approval_opens_review_gate():
    from tools.function_tools import mark_task_complete

    state = _state_with_plan(_task("task-1", requires_approval=True))
    state.workflow_phase = SystemPhase.EXECUTING
    ctx = make_run_context(state)
    result = await call_tool(mark_task_complete, ctx, task_id="task-1",
                             result_summary="Output ready.")

    assert state.awaiting_hitl_approval is True
    assert state.pending_gate_id == "task-1"
    assert "REVIEW REQUIRED" in result
    assert state.plan.tasks[0].status == TaskStatus.IN_PROGRESS


async def test_approve_step_finalizes_task():
    from tools.function_tools import approve_step
    from models.plan import Plan

    state = _state_with_plan(_task("task-1", requires_approval=True))
    state.awaiting_hitl_approval = True
    state.pending_gate_id = "task-1"
    state.workflow_phase = SystemPhase.AWAITING_TASK_APPROVAL
    state.plan.tasks[0].result = "Some result"
    ctx = make_run_context(state)

    await call_tool(approve_step, ctx, gate_id="task-1")

    assert state.plan.tasks[0].status == TaskStatus.COMPLETED
    assert "task-1" in state.completed_steps
    assert state.awaiting_hitl_approval is False


async def test_reject_step_resets_task_to_pending():
    from tools.function_tools import reject_step

    state = _state_with_plan(_task("task-1", requires_approval=True))
    state.awaiting_hitl_approval = True
    state.pending_gate_id = "task-1"
    state.workflow_phase = SystemPhase.AWAITING_TASK_APPROVAL
    state.plan.tasks[0].result = "Some result"
    ctx = make_run_context(state)

    await call_tool(reject_step, ctx, gate_id="task-1", comment="needs rework")

    assert state.plan.tasks[0].status == TaskStatus.PENDING
    assert state.plan.tasks[0].result is None
    assert state.awaiting_hitl_approval is False
    assert state.user_decisions[0]["decision"] == "rejected"


async def test_mark_task_complete_all_tasks_sets_job_completed():
    from tools.function_tools import mark_task_complete

    state = _state_with_plan(_task("task-1", requires_approval=False))
    state.workflow_phase = SystemPhase.EXECUTING
    ctx = make_run_context(state)
    await call_tool(mark_task_complete, ctx, task_id="task-1",
                    result_summary="Done.")

    assert state.status == JobStatus.COMPLETED


async def test_mark_task_complete_unknown_task_returns_error():
    from tools.function_tools import mark_task_complete

    state = _state_with_plan(_task("task-1"))
    ctx = make_run_context(state)
    result = await call_tool(mark_task_complete, ctx, task_id="task-99",
                             result_summary="Done.")

    assert "not found" in result


async def test_mark_task_complete_blocked_by_hitl_gate():
    from tools.function_tools import mark_task_complete

    state = _state_with_plan(_task("task-1"))
    state.awaiting_hitl_approval = True
    ctx = make_run_context(state)
    result = await call_tool(mark_task_complete, ctx, task_id="task-1",
                             result_summary="Done.")

    assert "Cannot mark task complete" in result
    assert state.plan.tasks[0].status == TaskStatus.PENDING


# ─────────────────────────────────────────────────────────────────────────────
# advance_phase
# ─────────────────────────────────────────────────────────────────────────────


async def test_advance_phase_no_definition_returns_message():
    from tools.function_tools import advance_phase

    state = JobState(description="job")
    ctx = make_run_context(state)
    result = await call_tool(advance_phase, ctx)

    assert "no domain phases" in result.lower()


async def test_advance_phase_moves_to_next_phase():
    from tools.function_tools import advance_phase

    wd = WorkflowDefinition(phases=["A", "B", "C"])
    state = JobState(description="job")
    state.workflow_definition = wd
    state.current_domain_phase = "A"
    ctx = make_run_context(state)
    result = await call_tool(advance_phase, ctx)

    assert state.current_domain_phase == "B"
    assert "A" in result
    assert "B" in result


async def test_advance_phase_at_last_returns_already_at_final():
    from tools.function_tools import advance_phase

    wd = WorkflowDefinition(phases=["A", "B"])
    state = JobState(description="job")
    state.workflow_definition = wd
    state.current_domain_phase = "B"
    ctx = make_run_context(state)
    result = await call_tool(advance_phase, ctx)

    assert "final" in result.lower()
    assert state.current_domain_phase == "B"  # unchanged


async def test_advance_phase_saves_state():
    from tools.function_tools import advance_phase

    wd = WorkflowDefinition(phases=["A", "B"])
    state = JobState(description="job")
    state.workflow_definition = wd
    state.current_domain_phase = "A"
    ctx = make_run_context(state)
    await call_tool(advance_phase, ctx)

    ctx.context.save.assert_called()
