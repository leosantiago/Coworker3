"""Tests for skill_bodies threading through the Planner and create_plan."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from coworker_agents.planner import PlannerAgent
from models.plan import PlanWithPhases, Task, WorkflowDefinition

from tests.conftest import call_tool, make_run_context
from models.job import JobState


def _planner():
    # Construct without hitting the network; we only test prompt composition.
    p = PlannerAgent.__new__(PlannerAgent)
    return p


def test_compose_prompt_includes_skill_bodies():
    p = _planner()
    prompt = p._compose_prompt(
        "Relocate the office",
        rag_context=None,
        skill_bodies=["OFFICE RELOCATION METHODOLOGY: 6 phases..."],
    )
    assert "ACTIVE SKILL PROCEDURES" in prompt
    assert "OFFICE RELOCATION METHODOLOGY" in prompt
    assert "Relocate the office" in prompt


def test_compose_prompt_skills_and_rag_coexist():
    p = _planner()
    prompt = p._compose_prompt(
        "job",
        rag_context="SOME KB CONTEXT",
        skill_bodies=["SKILL BODY"],
    )
    assert "SKILL BODY" in prompt
    assert "SOME KB CONTEXT" in prompt


def test_compose_prompt_no_skills_unchanged():
    p = _planner()
    prompt = p._compose_prompt("job", rag_context=None, skill_bodies=None)
    assert "ACTIVE SKILL PROCEDURES" not in prompt
    assert prompt == "Job description:\njob"


def test_prepend_skills_noop_when_empty():
    assert PlannerAgent._prepend_skills("X", None) == "X"
    assert PlannerAgent._prepend_skills("X", []) == "X"


async def test_create_plan_passes_active_skills_to_planner():
    """create_plan should forward loaded skill bodies to generate_plan."""
    from tools.function_tools import create_plan

    state = JobState(description="Relocate office")
    ctx = make_run_context(state)

    # active_skills is a real dict on the (mocked) context so .values() works.
    ctx.context.active_skills = {"plan_office_relocation": "RELOC BODY"}
    # document_count must return an int for the RAG guard.
    ctx.context.retriever.document_count = MagicMock(return_value=0)

    revised = PlanWithPhases(
        tasks=[Task(id="task-1", description="t", phase="Preparation")],
        workflow_definition=WorkflowDefinition(phases=["Preparation"]),
    )
    ctx.context.planner = MagicMock()
    ctx.context.planner.generate_plan = AsyncMock(return_value=revised)

    await call_tool(create_plan, ctx, job_description="Relocate office")

    _, kwargs = ctx.context.planner.generate_plan.call_args
    assert kwargs["skill_bodies"] == ["RELOC BODY"]
