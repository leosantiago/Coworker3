"""
Integration tests for the plan approval / rejection / refinement loop.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from models.job import JobState, SystemPhase, JobStatus
from models.plan import Task, Plan, PlanWithPhases, WorkflowDefinition
from tests.conftest import make_run_context, call_tool


def _plan_with_phases(phase_names=None, n_tasks=2) -> PlanWithPhases:
    phases = phase_names or ["Discovery", "Delivery"]
    wd = WorkflowDefinition(phases=phases)
    tasks = [
        Task(id=f"task-{i}", description=f"Task {i}", phase=phases[i % len(phases)])
        for i in range(1, n_tasks + 1)
    ]
    return PlanWithPhases(tasks=tasks, workflow_definition=wd)


# ─────────────────────────────────────────────────────────────────────────────
# approve_step — plan-approval gate
# ─────────────────────────────────────────────────────────────────────────────


async def test_approve_plan_gate_transitions_to_executing():
    from tools.function_tools import approve_step

    state = JobState(description="job")
    state.awaiting_hitl_approval = True
    state.pending_gate_id = "plan-approval"
    ctx = make_run_context(state)

    result = await call_tool(approve_step, ctx, gate_id="plan-approval")

    assert state.workflow_phase == SystemPhase.EXECUTING
    assert state.awaiting_hitl_approval is False
    assert state.pending_gate_id is None
    assert "approved" in result.lower()


async def test_approve_plan_gate_sets_status_in_progress():
    from tools.function_tools import approve_step

    state = JobState(description="job")
    state.awaiting_hitl_approval = True
    state.pending_gate_id = "plan-approval"
    ctx = make_run_context(state)

    await call_tool(approve_step, ctx, gate_id="plan-approval")

    assert state.status == JobStatus.IN_PROGRESS


async def test_approve_task_gate_records_decision():
    from tools.function_tools import approve_step

    state = JobState(description="job")
    state.plan = _plan_with_phases()          # task-1 exists in the plan
    state.awaiting_hitl_approval = True
    state.pending_gate_id = "task-1"
    state.workflow_phase = SystemPhase.AWAITING_TASK_APPROVAL
    ctx = make_run_context(state)

    await call_tool(approve_step, ctx, gate_id="task-1", comment="looks fine")

    assert state.awaiting_hitl_approval is False
    assert len(state.user_decisions) == 1
    assert state.user_decisions[0]["decision"] == "approved"
    assert state.plan.tasks[0].status.value == "completed"


# ─────────────────────────────────────────────────────────────────────────────
# reject_step — plan vs task
# ─────────────────────────────────────────────────────────────────────────────


async def test_reject_plan_gate_returns_revise_signal():
    from tools.function_tools import reject_step

    state = JobState(description="job")
    state.awaiting_hitl_approval = True
    state.pending_gate_id = "plan-approval"
    ctx = make_run_context(state)

    result = await call_tool(reject_step, ctx, gate_id="plan-approval",
                             comment="add testing tasks")

    assert "revise_plan" in result
    assert "add testing tasks" in result
    assert state.awaiting_hitl_approval is False


async def test_reject_plan_gate_does_not_record_task_decision():
    from tools.function_tools import reject_step

    state = JobState(description="job")
    state.awaiting_hitl_approval = True
    state.pending_gate_id = "plan-approval"
    ctx = make_run_context(state)

    await call_tool(reject_step, ctx, gate_id="plan-approval", comment="change it")

    assert len(state.user_decisions) == 0


async def test_reject_task_gate_records_decision():
    from tools.function_tools import reject_step

    state = JobState(description="job")
    state.plan = _plan_with_phases()          # task-1 exists in the plan
    state.awaiting_hitl_approval = True
    state.pending_gate_id = "task-1"
    state.workflow_phase = SystemPhase.AWAITING_TASK_APPROVAL
    ctx = make_run_context(state)

    result = await call_tool(reject_step, ctx, gate_id="task-1", comment="too risky")

    assert "task-1" in result
    assert len(state.user_decisions) == 1
    assert state.user_decisions[0]["decision"] == "rejected"
    assert state.user_decisions[0]["comment"] == "too risky"
    assert state.plan.tasks[0].status.value == "pending"


# ─────────────────────────────────────────────────────────────────────────────
# revise_plan
# ─────────────────────────────────────────────────────────────────────────────


async def test_revise_plan_requires_existing_plan():
    from tools.function_tools import revise_plan

    state = JobState(description="job")
    state.plan = None
    ctx = make_run_context(state)

    result = await call_tool(revise_plan, ctx, feedback="add more tasks")

    assert "No plan" in result


async def test_revise_plan_calls_planner_refine():
    from tools.function_tools import revise_plan

    original_plan = _plan_with_phases()
    state = JobState(description="job")
    state.plan = original_plan
    ctx = make_run_context(state)

    revised = _plan_with_phases(phase_names=["Research", "Build", "Review"], n_tasks=3)
    # planner lives on ctx.context (the CoworkerContext), not ctx (the RunContextWrapper)
    ctx.context.planner = MagicMock()
    ctx.context.planner.refine_plan = AsyncMock(return_value=revised)

    await call_tool(revise_plan, ctx, feedback="add a review phase")

    ctx.context.planner.refine_plan.assert_called_once_with(
        original_plan, "add a review phase", skill_bodies=None
    )


async def test_revise_plan_updates_job_state_plan():
    from tools.function_tools import revise_plan

    original = _plan_with_phases()
    state = JobState(description="job")
    state.plan = original
    ctx = make_run_context(state)

    revised = _plan_with_phases(phase_names=["Alpha", "Beta"], n_tasks=3)
    ctx.context.planner = MagicMock()
    ctx.context.planner.refine_plan = AsyncMock(return_value=revised)

    await call_tool(revise_plan, ctx, feedback="change phases")

    assert state.plan is revised
    assert state.workflow_definition.phases == ["Alpha", "Beta"]


async def test_revise_plan_reopens_approval_gate():
    from tools.function_tools import revise_plan

    state = JobState(description="job")
    state.plan = _plan_with_phases()
    state.awaiting_hitl_approval = False
    ctx = make_run_context(state)

    revised = _plan_with_phases()
    ctx.context.planner = MagicMock()
    ctx.context.planner.refine_plan = AsyncMock(return_value=revised)

    await call_tool(revise_plan, ctx, feedback="some feedback")

    assert state.awaiting_hitl_approval is True
    assert state.pending_gate_id == "plan-approval"
    assert state.workflow_phase == SystemPhase.AWAITING_PLAN_APPROVAL


async def test_revise_plan_returns_formatted_summary():
    from tools.function_tools import revise_plan

    state = JobState(description="job")
    state.plan = _plan_with_phases()
    ctx = make_run_context(state)

    revised = _plan_with_phases(phase_names=["Phase1", "Phase2"], n_tasks=2)
    ctx.context.planner = MagicMock()
    ctx.context.planner.refine_plan = AsyncMock(return_value=revised)

    result = await call_tool(revise_plan, ctx, feedback="change something")

    assert "Phase1" in result
    assert "Phase2" in result
    assert "task-1" in result
    assert "approval" in result.lower()


# ─────────────────────────────────────────────────────────────────────────────
# Full approve → reject → revise → approve cycle
# ─────────────────────────────────────────────────────────────────────────────


async def test_full_refinement_cycle():
    """Simulate: plan presented → rejected → revised → approved."""
    from tools.function_tools import reject_step, revise_plan, approve_step

    state = JobState(description="job")
    state.plan = _plan_with_phases()
    state.awaiting_hitl_approval = True
    state.pending_gate_id = "plan-approval"
    ctx = make_run_context(state)

    # Step 1: user rejects the plan
    reject_result = await call_tool(reject_step, ctx, gate_id="plan-approval",
                                    comment="needs more tasks")
    assert "revise_plan" in reject_result
    assert state.awaiting_hitl_approval is False

    # Step 2: orchestrator calls revise_plan
    revised = _plan_with_phases(n_tasks=4)
    ctx.context.planner = MagicMock()
    ctx.context.planner.refine_plan = AsyncMock(return_value=revised)
    await call_tool(revise_plan, ctx, feedback="needs more tasks")

    assert state.awaiting_hitl_approval is True
    assert state.pending_gate_id == "plan-approval"

    # Step 3: user approves the revised plan
    await call_tool(approve_step, ctx, gate_id="plan-approval")
    assert state.workflow_phase == SystemPhase.EXECUTING
    assert state.awaiting_hitl_approval is False
