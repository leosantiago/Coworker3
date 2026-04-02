"""Unit tests for the request_manual_task_output / submit_manual_output tools."""

from __future__ import annotations

import pytest

from models.job import JobState
from models.plan import Task, Plan, TaskStatus
from tests.conftest import make_run_context, call_tool


def _state_with_plan(*task_kwargs_list) -> JobState:
    tasks = [Task(**kw) for kw in task_kwargs_list]
    state = JobState(description="test job")
    state.plan = Plan(tasks=tasks)
    return state


# ─────────────────────────────────────────────────────────────────────────────
# request_manual_task_output
# ─────────────────────────────────────────────────────────────────────────────


async def test_request_sets_awaiting_flag():
    from tools.function_tools import request_manual_task_output

    state = _state_with_plan(
        dict(id="task-1", description="Interview stakeholders",
             expected_outputs=["stakeholder list", "requirements doc"])
    )
    ctx = make_run_context(state)
    await call_tool(request_manual_task_output, ctx, task_id="task-1")

    assert state.awaiting_manual_output is True
    assert state.pending_manual_task_id == "task-1"


async def test_request_returns_expected_outputs_in_message():
    from tools.function_tools import request_manual_task_output

    state = _state_with_plan(
        dict(id="task-1", description="Interview stakeholders",
             expected_outputs=["stakeholder list", "requirements doc"])
    )
    ctx = make_run_context(state)
    result = await call_tool(request_manual_task_output, ctx, task_id="task-1")

    assert "stakeholder list" in result
    assert "requirements doc" in result
    assert "MANUAL INPUT REQUIRED" in result


async def test_request_unknown_task_returns_error():
    from tools.function_tools import request_manual_task_output

    state = _state_with_plan(dict(id="task-1", description="A task"))
    ctx = make_run_context(state)
    result = await call_tool(request_manual_task_output, ctx, task_id="task-99")

    assert "not found" in result
    assert state.awaiting_manual_output is False


async def test_request_saves_state():
    from tools.function_tools import request_manual_task_output

    state = _state_with_plan(dict(id="task-1", description="A task"))
    ctx = make_run_context(state)
    await call_tool(request_manual_task_output, ctx, task_id="task-1")

    # The tool calls context.save() — ctx.context is the CoworkerContext mock
    ctx.context.save.assert_called()


# ─────────────────────────────────────────────────────────────────────────────
# submit_manual_output — guard conditions
# ─────────────────────────────────────────────────────────────────────────────


async def test_submit_when_not_awaiting_returns_nothing_changed():
    from tools.function_tools import submit_manual_output

    state = _state_with_plan(dict(id="task-1", description="A task"))
    state.awaiting_manual_output = False
    ctx = make_run_context(state)
    result = await call_tool(submit_manual_output, ctx, task_id="task-1",
                             user_output="some output")

    assert "Nothing was changed" in result


async def test_submit_with_wrong_task_id_returns_mismatch():
    from tools.function_tools import submit_manual_output

    state = _state_with_plan(dict(id="task-1", description="A task"))
    state.awaiting_manual_output = True
    state.pending_manual_task_id = "task-1"
    ctx = make_run_context(state)
    result = await call_tool(submit_manual_output, ctx, task_id="task-2",
                             user_output="some output")

    assert "Mismatch" in result


async def test_submit_empty_output_returns_validation_failure():
    from tools.function_tools import submit_manual_output

    state = _state_with_plan(dict(id="task-1", description="A task",
                                   expected_outputs=["report"]))
    state.awaiting_manual_output = True
    state.pending_manual_task_id = "task-1"
    ctx = make_run_context(state)
    result = await call_tool(submit_manual_output, ctx, task_id="task-1",
                             user_output="   ")

    assert "empty" in result.lower()
    assert state.awaiting_manual_output is True  # still blocked


# ─────────────────────────────────────────────────────────────────────────────
# submit_manual_output — validation warnings
# ─────────────────────────────────────────────────────────────────────────────


async def test_submit_missing_keyword_returns_warning():
    from tools.function_tools import submit_manual_output

    state = _state_with_plan(dict(id="task-1", description="A task",
                                   expected_outputs=["stakeholder analysis report"]))
    state.awaiting_manual_output = True
    state.pending_manual_task_id = "task-1"
    ctx = make_run_context(state)
    result = await call_tool(submit_manual_output, ctx, task_id="task-1",
                             user_output="Here is some generic text.")

    assert "warning" in result.lower() or "Validation warning" in result
    assert state.awaiting_manual_output is True


async def test_submit_covering_keywords_passes_validation():
    from tools.function_tools import submit_manual_output

    state = _state_with_plan(dict(id="task-1", description="A task",
                                   expected_outputs=["stakeholder list"]))
    state.awaiting_manual_output = True
    state.pending_manual_task_id = "task-1"
    ctx = make_run_context(state)
    result = await call_tool(submit_manual_output, ctx, task_id="task-1",
                             user_output="Here is the stakeholder list: Alice, Bob, Carol.")

    assert "accepted" in result.lower()
    assert state.awaiting_manual_output is False


# ─────────────────────────────────────────────────────────────────────────────
# submit_manual_output — storage and side-effects
# ─────────────────────────────────────────────────────────────────────────────


async def test_submit_stores_output_as_task_result():
    from tools.function_tools import submit_manual_output

    state = _state_with_plan(dict(id="task-1", description="A task",
                                   expected_outputs=["requirements document"]))
    state.awaiting_manual_output = True
    state.pending_manual_task_id = "task-1"
    ctx = make_run_context(state)
    user_text = "Here is the requirements document with all the details."
    await call_tool(submit_manual_output, ctx, task_id="task-1", user_output=user_text)

    task = state.plan.get_task("task-1")
    assert task.result == user_text


async def test_submit_clears_manual_output_state():
    from tools.function_tools import submit_manual_output

    state = _state_with_plan(dict(id="task-1", description="A task",
                                   expected_outputs=["requirements"]))
    state.awaiting_manual_output = True
    state.pending_manual_task_id = "task-1"
    ctx = make_run_context(state)
    await call_tool(submit_manual_output, ctx, task_id="task-1",
                    user_output="Here are the requirements details from the client.")

    assert state.awaiting_manual_output is False
    assert state.pending_manual_task_id is None


async def test_submit_ingests_output_into_retriever():
    from tools.function_tools import submit_manual_output

    state = _state_with_plan(dict(id="task-1", description="A task",
                                   expected_outputs=["report"]))
    state.awaiting_manual_output = True
    state.pending_manual_task_id = "task-1"
    ctx = make_run_context(state)
    user_text = "Here is the full report document with all information."
    await call_tool(submit_manual_output, ctx, task_id="task-1", user_output=user_text)

    # Retriever lives on ctx.context (the CoworkerContext mock)
    assert len(ctx.context.retriever.ingested) == 1
    ingested_text, ingested_source = ctx.context.retriever.ingested[0]
    assert ingested_text == user_text
    assert "task-1" in ingested_source


async def test_mark_task_complete_blocked_while_awaiting_manual_output():
    from tools.function_tools import mark_task_complete

    state = _state_with_plan(dict(id="task-1", description="A task"))
    state.awaiting_manual_output = True
    ctx = make_run_context(state)
    result = await call_tool(mark_task_complete, ctx, task_id="task-1",
                             result_summary="done")

    assert "Cannot mark task complete" in result
    assert "manual" in result.lower()
