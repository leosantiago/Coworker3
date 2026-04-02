"""Shared fixtures for the Coworker3 test suite."""

from __future__ import annotations

import pytest

from models.plan import Task, Plan, PlanWithPhases, WorkflowDefinition
from models.job import JobState


# ─────────────────────────────────────────────────────────────────────────────
# WorkflowDefinition / plan fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def three_phases() -> WorkflowDefinition:
    return WorkflowDefinition(phases=["Discovery", "Analysis", "Delivery"])


@pytest.fixture
def simple_task() -> Task:
    return Task(
        id="task-1",
        description="Gather requirements",
        expected_outputs=["requirements document", "stakeholder list"],
        phase="Discovery",
    )


@pytest.fixture
def plan_with_phases(three_phases, simple_task) -> PlanWithPhases:
    tasks = [
        simple_task,
        Task(id="task-2", description="Analyse data", phase="Analysis",
             expected_outputs=["analysis report"]),
        Task(id="task-3", description="Write final report", phase="Delivery",
             expected_outputs=["report.md"]),
    ]
    return PlanWithPhases(tasks=tasks, workflow_definition=three_phases)


@pytest.fixture
def job_state_with_phases(plan_with_phases, three_phases) -> JobState:
    state = JobState(description="Test job")
    state.plan = plan_with_phases
    state.workflow_definition = three_phases
    state.current_domain_phase = three_phases.phases[0]
    return state


# ─────────────────────────────────────────────────────────────────────────────
# Mock CoworkerContext helpers
# ─────────────────────────────────────────────────────────────────────────────


class _NullRetriever:
    """Retriever stub that records ingest calls without hitting any API."""

    def __init__(self):
        self.ingested: list[tuple[str, str]] = []

    def ingest(self, text: str, source: str = "unknown") -> int:
        self.ingested.append((text, source))
        return 1

    def retrieve(self, query, top_k=5):
        return []

    def document_count(self):
        return 0


def make_mock_context(job_state: JobState | None = None):
    """Return a minimal CoworkerContext-like object for tool testing."""
    from unittest.mock import MagicMock
    from config import Config

    ctx = MagicMock()
    ctx.config = Config()
    ctx.job_state = job_state or JobState(description="mock job")
    ctx.retriever = _NullRetriever()
    ctx.save = MagicMock()
    return ctx


def make_run_context(job_state: JobState | None = None):
    """Return a RunContextWrapper-like mock for @function_tool tests."""
    from unittest.mock import MagicMock
    wrapper = MagicMock()
    wrapper.context = make_mock_context(job_state)
    return wrapper


async def call_tool(tool, ctx, **kwargs) -> str:
    """
    Invoke a @function_tool decorated tool for testing.

    @function_tool wraps functions in a FunctionTool object whose underlying
    async function is exposed via on_invoke_tool(ctx, json_args_string).
    """
    import json
    return await tool.on_invoke_tool(ctx, json.dumps(kwargs))
