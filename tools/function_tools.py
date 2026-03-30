"""
OpenAI Agents SDK @function_tool wrappers.

Every tool that the Orchestrator Agent can invoke is defined here as a
@function_tool decorated async function. The first parameter — always named
`ctx` with type RunContextWrapper[CoworkerContext] — gives access to shared
state and tool implementations. It is handled automatically by the SDK and is
NOT exposed as a parameter to the LLM.

Adding a new tool:
1. Implement the logic class in tools/
2. Register it in tools/tool_registry.py
3. Add a @function_tool function here
4. Add it to the Orchestrator's `tools` list in agents/orchestrator.py
"""

from __future__ import annotations

import json

from agents import RunContextWrapper, function_tool

from context import CoworkerContext
from models.hitl import HitlGate, HitlDecision
from models.job import JobStatus, WorkflowPhase
from models.plan import TaskStatus
from tools.tool_registry import TOOL_REGISTRY


# ─────────────────────────────────────────────────────────────────────────────
# Plan management
# ─────────────────────────────────────────────────────────────────────────────


@function_tool
async def create_plan(
    ctx: RunContextWrapper[CoworkerContext], job_description: str
) -> str:
    """
    Generate a structured task plan for the given job description.

    Before calling the Planner, this tool queries the knowledge base for any
    domain-specific instructions, constraints, or methodology guidelines that
    should shape the plan. If relevant documents are found they are injected
    into the Planner's prompt so the plan reflects them.

    Call this at the start of a new job before executing any tasks.
    Returns a human-readable summary of the generated plan.
    """
    context = ctx.context

    # ── RAG-informed planning ────────────────────────────────────────────────
    # Query the knowledge base for planning-relevant context before calling
    # the Planner. This allows stored instructions, templates, or constraints
    # to influence the generated plan.
    rag_context = ""
    kb_size = context.retriever.document_count()
    if kb_size > 0:
        docs = context.retriever.retrieve(
            f"planning instructions methodology constraints for: {job_description}",
            top_k=context.config.rag_top_k,
        )
        if docs:
            rag_context = "\n\n---\n\n".join(
                f"[Source: {doc.source}]\n{doc.text}" for doc in docs
            )

    plan = await context.planner.generate_plan(
        job_description, rag_context=rag_context or None
    )
    context.job_state.plan = plan
    context.job_state.description = job_description
    context.job_state.status = JobStatus.PLANNING
    context.job_state.workflow_phase = WorkflowPhase.AWAITING_PLAN_APPROVAL
    context.save()

    rag_note = (
        f"\n[Planning used {len(rag_context.splitlines())} lines of knowledge base context]"
        if rag_context else
        "\n[No knowledge base context available — plan based on LLM knowledge only]"
    )

    lines = [f"Plan generated with {len(plan.tasks)} tasks:{rag_note}\n"]
    for task in plan.tasks:
        deps = f" (depends on: {', '.join(task.dependencies)})" if task.dependencies else ""
        approval = " [requires approval]" if task.requires_approval else ""
        lines.append(f"  [{task.id}] {task.description}{deps}{approval}")
    lines.append(
        "\nPresent this plan to the user and ask for approval before proceeding."
    )
    return "\n".join(lines)


@function_tool
async def get_job_status(ctx: RunContextWrapper[CoworkerContext]) -> str:
    """
    Return a summary of the current job state, plan progress, and pending tasks.
    """
    context = ctx.context
    state = context.job_state

    if state.plan is None:
        return f"Job: {state.description}\nStatus: {state.status.value} — no plan yet."

    total = len(state.plan.tasks)
    completed = len(state.plan.completed_tasks())
    current = state.plan.current_task()

    lines = [
        f"Job: {state.description}",
        f"Status: {state.status.value} | Phase: {state.workflow_phase.value}",
        f"Progress: {completed}/{total} tasks completed",
        "",
        "Tasks:",
    ]
    for task in state.plan.tasks:
        marker = {"completed": "✓", "in_progress": "→", "skipped": "↷", "failed": "✗"}.get(
            task.status.value, "○"
        )
        lines.append(f"  {marker} [{task.id}] {task.description}")

    if current:
        lines.append(f"\nNext: [{current.id}] {current.description}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Human-in-the-loop gates
# ─────────────────────────────────────────────────────────────────────────────


@function_tool
async def request_hitl_gate(
    ctx: RunContextWrapper[CoworkerContext],
    task_id: str,
    proposed_action: str,
) -> str:
    """
    Create a human approval gate before executing a significant task.

    Call this before every task that has requires_approval=True.
    After calling this tool, STOP and wait for the user to respond.
    The user will type /approve or /reject [comment] to continue.
    """
    context = ctx.context

    if not context.config.hitl_enabled:
        return f"HITL disabled — auto-approving task {task_id}."

    task = context.job_state.plan and context.job_state.plan.get_task(task_id)
    task_description = task.description if task else task_id

    gate = HitlGate(
        task_id=task_id,
        task_description=task_description,
        proposed_action=proposed_action,
    )
    context.pending_gate = gate
    context.job_state.awaiting_hitl_approval = True
    context.job_state.pending_gate_id = gate.gate_id
    context.save()

    return (
        f"[APPROVAL REQUIRED — gate {gate.gate_id}]\n"
        f"Task: {task_description}\n"
        f"Proposed action: {proposed_action}\n\n"
        f"Please review and respond:\n"
        f"  /approve           — proceed with this task\n"
        f"  /reject [comment]  — cancel and provide feedback"
    )


@function_tool
async def approve_step(
    ctx: RunContextWrapper[CoworkerContext],
    gate_id: str,
    comment: str = "",
) -> str:
    """
    Record a user approval decision and clear the HITL gate so execution can continue.

    Call this only after the user has explicitly approved (/approve).
    """
    context = ctx.context

    decision = HitlDecision(
        gate_id=gate_id,
        task_id=context.job_state.pending_gate_id or "",
        approved=True,
        user_comment=comment,
    )
    context.job_state.record_decision(
        task_id=decision.task_id, decision="approved", comment=comment
    )
    context.job_state.awaiting_hitl_approval = False
    context.job_state.pending_gate_id = None
    context.pending_gate = None
    context.job_state.status = JobStatus.IN_PROGRESS
    context.save()

    return f"Approved. Proceeding with task execution."


@function_tool
async def reject_step(
    ctx: RunContextWrapper[CoworkerContext],
    gate_id: str,
    comment: str = "",
) -> str:
    """
    Record a rejection and roll back to the rejected task so it can be revised.

    Call this only after the user has explicitly rejected (/reject).
    """
    context = ctx.context
    task_id = context.job_state.pending_gate_id or ""

    context.job_state.record_decision(
        task_id=task_id, decision="rejected", comment=comment
    )
    context.job_state.awaiting_hitl_approval = False
    context.job_state.pending_gate_id = None
    context.pending_gate = None

    context.save()
    return (
        f"Task {task_id!r} rejected. Reason: {comment or 'no comment provided'}.\n"
        f"The task has been reset. You may modify the plan or ask the user for guidance."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Task lifecycle
# ─────────────────────────────────────────────────────────────────────────────


@function_tool
async def mark_task_complete(
    ctx: RunContextWrapper[CoworkerContext],
    task_id: str,
    result_summary: str,
) -> str:
    """
    Mark a task as completed and record the result.

    Do NOT call this if the HITL gate has not been cleared yet — the job state
    check will reject the call.
    """
    context = ctx.context

    if context.job_state.awaiting_hitl_approval:
        return (
            "Cannot mark task complete: a human approval gate is still open. "
            "Wait for the user to /approve or /reject first."
        )

    task = context.job_state.plan and context.job_state.plan.get_task(task_id)
    if task is None:
        return f"Task {task_id!r} not found in the plan."

    task.status = TaskStatus.COMPLETED
    task.result = result_summary
    context.job_state.completed_steps.append(task_id)
    context.job_state.status = JobStatus.IN_PROGRESS

    # Promote to COMPLETED when every task is done
    if context.job_state.plan.is_complete():
        context.job_state.status = JobStatus.COMPLETED
        try:
            context.job_state.transition_to(WorkflowPhase.COMPLETED)
        except ValueError:
            pass

    context.save()

    return f"Task {task_id!r} marked complete. Result recorded."


@function_tool
async def save_artifact(
    ctx: RunContextWrapper[CoworkerContext],
    name: str,
    file_path: str,
    description: str = "",
) -> str:
    """
    Register a produced file as an artifact of the current job.

    Artifacts are listed in the job summary and persisted in the session.
    """
    context = ctx.context
    context.job_state.artifacts[name] = file_path
    context.save()
    return f"Artifact '{name}' registered at: {file_path}"


# ─────────────────────────────────────────────────────────────────────────────
# Code execution
# ─────────────────────────────────────────────────────────────────────────────


@function_tool
async def execute_python_code(
    ctx: RunContextWrapper[CoworkerContext], code: str
) -> str:
    """
    Execute Python code in a sandboxed subprocess and return the output.

    The code runs in a separate process with a configurable timeout. Use this
    for data processing, calculations, or generating outputs programmatically.
    """
    if not TOOL_REGISTRY.is_available("execute_python_code"):
        return TOOL_REGISTRY.unavailable_message("execute_python_code")

    context = ctx.context
    result = context.code_executor.run(code)
    return result.to_string(max_chars=context.config.max_tool_output_chars)


# ─────────────────────────────────────────────────────────────────────────────
# File management
# ─────────────────────────────────────────────────────────────────────────────


@function_tool
async def read_file(
    ctx: RunContextWrapper[CoworkerContext], relative_path: str
) -> str:
    """
    Read the contents of a file from the workspace directory.

    Paths are relative to the workspace root. Parent directory traversal
    (../) is not allowed.
    """
    if not TOOL_REGISTRY.is_available("read_file"):
        return TOOL_REGISTRY.unavailable_message("read_file")

    result = ctx.context.file_manager.read(relative_path)
    return result.to_string(max_chars=ctx.context.config.max_tool_output_chars)


@function_tool
async def write_file(
    ctx: RunContextWrapper[CoworkerContext], relative_path: str, content: str
) -> str:
    """
    Write content to a file in the workspace directory.

    Creates the file (and any missing parent directories) if it does not exist.
    Overwrites existing content.
    """
    if not TOOL_REGISTRY.is_available("write_file"):
        return TOOL_REGISTRY.unavailable_message("write_file")

    result = ctx.context.file_manager.write(relative_path, content)
    return result.to_string()


@function_tool
async def list_workspace_files(ctx: RunContextWrapper[CoworkerContext]) -> str:
    """
    Return a list of all files currently in the workspace directory.
    """
    if not TOOL_REGISTRY.is_available("list_workspace_files"):
        return TOOL_REGISTRY.unavailable_message("list_workspace_files")

    result = ctx.context.file_manager.list_files()
    return result.to_string()


# ─────────────────────────────────────────────────────────────────────────────
# Document generation
# ─────────────────────────────────────────────────────────────────────────────


@function_tool
async def generate_document(
    ctx: RunContextWrapper[CoworkerContext],
    title: str,
    content: str,
    filename: str = "",
) -> str:
    """
    Create a Markdown document and save it to the output directory.

    Args:
        title:    Document title used in the H1 heading.
        content:  Main body in Markdown format.
        filename: Optional filename (e.g. "report.md"). Auto-generated if omitted.
    """
    if not TOOL_REGISTRY.is_available("generate_document"):
        return TOOL_REGISTRY.unavailable_message("generate_document")

    result = ctx.context.doc_generator.generate(title=title, content=content, filename=filename)
    return result.to_string()


# ─────────────────────────────────────────────────────────────────────────────
# Expert / RAG
# ─────────────────────────────────────────────────────────────────────────────


@function_tool
async def get_expert_answer(
    ctx: RunContextWrapper[CoworkerContext], question: str
) -> str:
    """
    Query the Expert Agent for domain-specific knowledge.

    The Expert retrieves relevant context from the job's knowledge base and
    uses it to provide an accurate, grounded answer.
    """
    if not TOOL_REGISTRY.is_available("get_expert_answer"):
        return TOOL_REGISTRY.unavailable_message("get_expert_answer")

    return await ctx.context.expert.answer(question)


@function_tool
async def ingest_knowledge(
    ctx: RunContextWrapper[CoworkerContext],
    text: str,
    source: str = "user",
) -> str:
    """
    Add text to the job's RAG knowledge base.

    Use this to store reference material, documentation, or domain knowledge
    that the Expert Agent can retrieve when answering questions.

    Args:
        text:   Raw text to store (will be chunked and embedded automatically).
        source: Label identifying the source of this knowledge (e.g. "manual", "url").
    """
    if not TOOL_REGISTRY.is_available("ingest_knowledge"):
        return TOOL_REGISTRY.unavailable_message("ingest_knowledge")

    count = ctx.context.expert.ingest_knowledge(text, source=source)
    return f"Stored {count} knowledge chunks from source '{source}'."
