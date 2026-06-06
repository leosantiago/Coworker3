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
from pathlib import Path

from agents import RunContextWrapper, function_tool

from context import CoworkerContext
from models.hitl import HitlGate, HitlDecision
from models.job import JobStatus, WorkflowPhase
from models.plan import TaskStatus
from tools.tool_registry import TOOL_REGISTRY
from utils.document_reader import iter_supported_files, read_document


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

    skill_bodies = list(context.active_skills.values()) or None
    plan = await context.planner.generate_plan(
        job_description, rag_context=rag_context or None, skill_bodies=skill_bodies
    )
    context.job_state.plan = plan
    context.job_state.description = job_description
    context.job_state.status = JobStatus.PLANNING
    context.job_state.workflow_phase = WorkflowPhase.AWAITING_PLAN_APPROVAL

    # Store dynamic workflow definition and initialise domain phase tracking
    if hasattr(plan, "workflow_definition"):
        context.job_state.workflow_definition = plan.workflow_definition
        context.job_state.current_domain_phase = (
            plan.workflow_definition.phases[0] if plan.workflow_definition.phases else None
        )

    # Open a plan-approval HITL gate so /approve and /reject work via slash commands
    context.job_state.awaiting_hitl_approval = True
    context.job_state.pending_gate_id = "plan-approval"

    context.save()

    rag_note = (
        f"\n[Planning used {len(rag_context.splitlines())} lines of knowledge base context]"
        if rag_context else
        "\n[No knowledge base context available — plan based on LLM knowledge only]"
    )

    lines = [f"Plan generated with {len(plan.tasks)} tasks:{rag_note}\n"]

    # Show domain phases if defined
    if hasattr(plan, "workflow_definition") and plan.workflow_definition:
        phases_str = " → ".join(plan.workflow_definition.phases)
        lines.append(f"Domain phases: {phases_str}\n")

    for task in plan.tasks:
        deps = f" (depends on: {', '.join(task.dependencies)})" if task.dependencies else ""
        approval = " [requires approval]" if task.requires_approval else ""
        phase_tag = f" [{task.phase}]" if task.phase else ""
        lines.append(f"  [{task.id}]{phase_tag} {task.description}{deps}{approval}")
    lines.append(
        "\nPresent this plan to the user and ask for approval before proceeding."
    )
    return "\n".join(lines)


@function_tool
async def revise_plan(
    ctx: RunContextWrapper[CoworkerContext],
    feedback: str,
) -> str:
    """
    Revise the current plan based on user feedback and re-open it for approval.

    Call this immediately after reject_step returns a plan-rejection signal.
    The Planner will incorporate the feedback into the existing plan rather than
    generating a new one from scratch, preserving context and structure.

    After this tool returns, present the revised plan to the user and wait for
    their /approve or /reject response.

    Args:
        feedback: The user's rejection comment describing the desired changes.
    """
    context = ctx.context

    if context.job_state.plan is None:
        return "No plan exists to revise. Call create_plan first."

    skill_bodies = list(context.active_skills.values()) or None
    revised = await context.planner.refine_plan(
        context.job_state.plan, feedback, skill_bodies=skill_bodies
    )

    context.job_state.plan = revised
    context.job_state.status = JobStatus.PLANNING
    context.job_state.workflow_phase = WorkflowPhase.AWAITING_PLAN_APPROVAL

    # Update workflow definition if the revised plan changed the phases
    if hasattr(revised, "workflow_definition"):
        context.job_state.workflow_definition = revised.workflow_definition
        context.job_state.current_domain_phase = (
            revised.workflow_definition.phases[0]
            if revised.workflow_definition.phases else None
        )

    # Re-open the plan-approval gate
    context.job_state.awaiting_hitl_approval = True
    context.job_state.pending_gate_id = "plan-approval"
    context.save()

    lines = [f"Plan revised with {len(revised.tasks)} tasks (feedback: {feedback!r}):\n"]

    if hasattr(revised, "workflow_definition") and revised.workflow_definition:
        phases_str = " → ".join(revised.workflow_definition.phases)
        lines.append(f"Domain phases: {phases_str}\n")

    for task in revised.tasks:
        deps = f" (depends on: {', '.join(task.dependencies)})" if task.dependencies else ""
        approval = " [requires approval]" if task.requires_approval else ""
        phase_tag = f" [{task.phase}]" if task.phase else ""
        lines.append(f"  [{task.id}]{phase_tag} {task.description}{deps}{approval}")

    lines.append("\nPresent this revised plan to the user and ask for approval.")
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
        f"Status: {state.status.value} | System phase: {state.workflow_phase.value}",
        f"Progress: {completed}/{total} tasks completed",
        "",
    ]

    # Domain phase summary (if defined)
    if state.workflow_definition:
        lines.append(state.domain_phase_summary())
        lines.append("")

    lines.append("Tasks:")
    for task in state.plan.tasks:
        marker = {"completed": "✓", "in_progress": "→", "skipped": "↷", "failed": "✗"}.get(
            task.status.value, "○"
        )
        phase_tag = f" [{task.phase}]" if task.phase else ""
        lines.append(f"  {marker} [{task.id}]{phase_tag} {task.description}")

    if current:
        lines.append(f"\nNext: [{current.id}] {current.description}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Human-in-the-loop gates
# ─────────────────────────────────────────────────────────────────────────────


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

    gate_id_actual = context.job_state.pending_gate_id or ""

    # Plan-approval gate: transition to EXECUTING rather than recording a task decision
    if gate_id_actual == "plan-approval":
        context.job_state.awaiting_hitl_approval = False
        context.job_state.pending_gate_id = None
        context.pending_gate = None
        context.job_state.workflow_phase = WorkflowPhase.EXECUTING
        context.job_state.status = JobStatus.IN_PROGRESS
        context.save()
        return "Plan approved. You may now begin executing the tasks."

    # Task gate: the task has already run — approval finalizes it as COMPLETED.
    task_id = gate_id_actual
    context.job_state.record_decision(task_id=task_id, decision="approved", comment=comment)
    context.job_state.awaiting_hitl_approval = False
    context.job_state.pending_gate_id = None
    context.pending_gate = None

    task = context.job_state.plan and context.job_state.plan.get_task(task_id)
    if task is not None:
        task.status = TaskStatus.COMPLETED
        if task_id not in context.job_state.completed_steps:
            context.job_state.completed_steps.append(task_id)

    context.job_state.status = JobStatus.IN_PROGRESS
    try:
        context.job_state.transition_to(WorkflowPhase.EXECUTING)
    except ValueError:
        pass

    if context.job_state.plan and context.job_state.plan.is_complete():
        context.job_state.status = JobStatus.COMPLETED
        try:
            context.job_state.transition_to(WorkflowPhase.COMPLETED)
        except ValueError:
            pass

    context.save()
    return f"Task {task_id!r} approved and marked complete."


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
    gate_id_actual = context.job_state.pending_gate_id or ""

    context.job_state.awaiting_hitl_approval = False
    context.job_state.pending_gate_id = None
    context.pending_gate = None
    context.save()

    # Plan-approval rejection → instruct the Orchestrator to call revise_plan
    if gate_id_actual == "plan-approval":
        return (
            f"Plan rejected. User feedback: {comment or 'no comment provided'}.\n"
            f"Call revise_plan with the user's feedback to produce a revised plan, "
            f"then present it to the user for approval again."
        )

    # Task-level rejection → reset task so it can be retried.
    task_id = gate_id_actual
    context.job_state.record_decision(task_id=task_id, decision="rejected", comment=comment)

    task = context.job_state.plan and context.job_state.plan.get_task(task_id)
    if task is not None:
        task.status = TaskStatus.PENDING
        task.result = None

    try:
        context.job_state.transition_to(WorkflowPhase.EXECUTING)
    except ValueError:
        pass

    context.save()
    return (
        f"Task {task_id!r} output rejected. Reason: {comment or 'no comment provided'}.\n"
        f"The task has been reset to PENDING. Ask the user how they would like to proceed, "
        f"then re-execute and call mark_task_complete again."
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
    Record the result of a completed task.

    For tasks with requires_approval=True this opens a post-execution review
    gate — the task is not finalised until the user responds /approve or /reject.
    Present the result to the user and STOP; wait for their response.

    For tasks with requires_approval=False the task is marked COMPLETED immediately.

    Do NOT call this if another HITL gate is already open.
    """
    context = ctx.context

    if context.job_state.awaiting_hitl_approval:
        return (
            "Cannot mark task complete: a human approval gate is already open. "
            "Wait for the user to /approve or /reject first."
        )

    if context.job_state.awaiting_manual_output:
        return (
            "Cannot mark task complete: waiting for the user to supply manual outputs. "
            "Call submit_manual_output once the user has provided them."
        )

    task = context.job_state.plan and context.job_state.plan.get_task(task_id)
    if task is None:
        return f"Task {task_id!r} not found in the plan."

    task.result = result_summary

    # Tasks that require approval: open a post-execution review gate.
    if task.requires_approval:
        if not context.config.hitl_enabled:
            # HITL disabled — skip the gate and complete immediately.
            pass
        else:
            gate = HitlGate(
                task_id=task_id,
                task_description=task.description,
                proposed_action=f"Review output of: {task.description}",
            )
            context.pending_gate = gate
            context.job_state.awaiting_hitl_approval = True
            context.job_state.pending_gate_id = task_id
            task.status = TaskStatus.IN_PROGRESS
            try:
                context.job_state.transition_to(WorkflowPhase.AWAITING_TASK_APPROVAL)
            except ValueError:
                pass
            context.save()
            preview = result_summary[:300] + ("…" if len(result_summary) > 300 else "")
            return (
                f"[REVIEW REQUIRED — task {task_id}]\n"
                f"Task: {task.description}\n\n"
                f"Result preview:\n{preview}\n\n"
                f"Present this output to the user and ask for their decision:\n"
                f"  /approve           — accept the result and continue\n"
                f"  /reject [comment]  — reject and describe what needs to change"
            )

    # No approval required — mark COMPLETED immediately.
    task.status = TaskStatus.COMPLETED
    context.job_state.completed_steps.append(task_id)
    context.job_state.status = JobStatus.IN_PROGRESS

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


@function_tool
async def ingest_document(
    ctx: RunContextWrapper[CoworkerContext],
    path: str,
    scope: str = "job",
) -> str:
    """
    Load a document (or directory of documents) from disk into a knowledge base.

    Supported formats: .txt, .md, .rst, .pdf, .docx. Directories are scanned
    recursively for supported files. Use this when the user asks something like
    "load the offices doc" or "add the files in docs/ to the knowledge base".

    Args:
        path:  File or directory path. Relative paths resolve against the
               current working directory.
        scope: Either "job" (default — ingest into this job's KB) or "global"
               (ingest into the shared, cross-job KB visible to every job).
    """
    if not TOOL_REGISTRY.is_available("ingest_document"):
        return TOOL_REGISTRY.unavailable_message("ingest_document")

    scope_norm = scope.strip().lower()
    if scope_norm not in {"job", "global"}:
        return (
            f"Invalid scope '{scope}'. Use 'job' for this job's KB or "
            f"'global' for the shared cross-job KB."
        )

    retriever = ctx.context.retriever
    if scope_norm == "global" and retriever._shared_store is None:
        return "Shared KB is not configured for this session; cannot ingest with scope='global'."

    target = Path(path).expanduser()
    if not target.exists():
        return f"Path not found: {path}"

    def _ingest_text(text: str, source: str) -> int:
        if scope_norm == "global":
            return retriever.ingest_shared(text, source=source)
        return retriever.ingest(text, source=source)

    scope_label = "shared KB" if scope_norm == "global" else "job KB"

    if target.is_file():
        try:
            text, fmt = read_document(target)
        except (FileNotFoundError, ValueError, ImportError) as exc:
            return f"Failed to read {target.name}: {exc}"
        if not text.strip():
            return f"Skipped empty file: {target.name}"
        chunks = _ingest_text(text, source=target.name)
        return f"Loaded {chunks} chunks from {target.name} ({fmt}) into {scope_label}."

    # Directory: recursively ingest supported files
    files = list(iter_supported_files(target, recursive=True))
    if not files:
        return f"No supported files found under {target}."

    total_chunks = 0
    succeeded = 0
    failures: list[str] = []
    for file_path in files:
        try:
            text, _fmt = read_document(file_path)
            if not text.strip():
                continue
            total_chunks += _ingest_text(text, source=file_path.name)
            succeeded += 1
        except Exception as exc:
            failures.append(f"{file_path.name}: {exc}")

    summary = (
        f"Loaded {succeeded}/{len(files)} files ({total_chunks} chunks) "
        f"from {target} into {scope_label}."
    )
    if failures:
        summary += " Failures: " + "; ".join(failures[:5])
        if len(failures) > 5:
            summary += f" (+{len(failures) - 5} more)"
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Domain phase management
# ─────────────────────────────────────────────────────────────────────────────


@function_tool
async def advance_phase(ctx: RunContextWrapper[CoworkerContext]) -> str:
    """
    Advance the job to the next domain phase in the workflow.

    Call this after all tasks in the current domain phase are completed and
    before starting tasks in the next phase. Returns the new phase name,
    or a message if the job is already at the final phase.
    """
    context = ctx.context
    state = context.job_state

    if state.workflow_definition is None:
        return "This job has no domain phases defined."

    previous = state.current_domain_phase or "(not started)"
    new_phase = state.advance_domain_phase()

    if new_phase is None:
        return (
            f"Already at the final phase: '{previous}'. "
            f"No further domain phases to advance to."
        )

    context.save()
    return (
        f"Advanced from phase '{previous}' to '{new_phase}'.\n\n"
        f"{state.domain_phase_summary()}"
    )


@function_tool
async def get_phase_status(ctx: RunContextWrapper[CoworkerContext]) -> str:
    """
    Return a summary of the current domain phase progress.

    Shows all phases, marks which ones are done, the current one, and pending ones.
    """
    return ctx.context.job_state.domain_phase_summary()


# ─────────────────────────────────────────────────────────────────────────────
# Manual task output (human-in-the-loop for non-automatable tasks)
# ─────────────────────────────────────────────────────────────────────────────


@function_tool
async def request_manual_task_output(
    ctx: RunContextWrapper[CoworkerContext],
    task_id: str,
) -> str:
    """
    Signal that a task cannot be automated and the user must supply its outputs.

    Call this when none of the available tools can carry out the task. After
    calling this tool, present the expected outputs to the user and STOP — wait
    for them to provide the information before continuing.

    The user should supply the outputs in their next message. Once they do,
    call submit_manual_output to store and validate them.
    """
    context = ctx.context
    state = context.job_state

    task = state.plan and state.plan.get_task(task_id)
    if task is None:
        return f"Task {task_id!r} not found in the plan."

    state.awaiting_manual_output = True
    state.pending_manual_task_id = task_id
    context.save()

    expected = task.expected_outputs
    if expected:
        outputs_list = "\n".join(f"  • {o}" for o in expected)
        outputs_section = f"\n\nExpected outputs:\n{outputs_list}"
    else:
        outputs_section = ""

    return (
        f"[MANUAL INPUT REQUIRED — task {task_id}]\n"
        f"Task: {task.description}{outputs_section}\n\n"
        f"This task cannot be completed automatically. "
        f"Please ask the user to provide the outputs listed above. "
        f"Once they respond, call submit_manual_output with their answer."
    )


@function_tool
async def submit_manual_output(
    ctx: RunContextWrapper[CoworkerContext],
    task_id: str,
    user_output: str,
) -> str:
    """
    Accept and validate the user-supplied output for a manual task.

    Call this after the user has provided the outputs requested by
    request_manual_task_output. This tool validates that the response is
    non-empty and addresses the task's expected outputs, stores it as the
    task result, and clears the manual-output block so execution can continue.

    Args:
        task_id:     The task ID whose output is being submitted.
        user_output: The full text of the user's response (their supplied output).
    """
    context = ctx.context
    state = context.job_state

    if not state.awaiting_manual_output:
        return "No manual output is currently expected. Nothing was changed."

    if state.pending_manual_task_id and state.pending_manual_task_id != task_id:
        return (
            f"Mismatch: currently waiting for manual output for task "
            f"'{state.pending_manual_task_id}', not '{task_id}'."
        )

    task = state.plan and state.plan.get_task(task_id)
    if task is None:
        return f"Task {task_id!r} not found in the plan."

    # ── Validation ────────────────────────────────────────────────────────────
    if not user_output.strip():
        return (
            "Validation failed: the supplied output is empty. "
            "Please ask the user to provide the actual content."
        )

    missing: list[str] = []
    for expected_item in task.expected_outputs:
        # Lightweight keyword check — each expected output label should appear
        # somewhere in what the user provided (case-insensitive).
        keywords = [w for w in expected_item.lower().split() if len(w) > 3]
        if keywords and not any(kw in user_output.lower() for kw in keywords):
            missing.append(expected_item)

    if missing:
        missing_str = "\n".join(f"  • {m}" for m in missing)
        return (
            f"Validation warning: the following expected outputs may not have been "
            f"addressed:\n{missing_str}\n\n"
            f"Ask the user to supplement their answer, or call submit_manual_output "
            f"again with the complete response once they do."
        )

    # ── Store ─────────────────────────────────────────────────────────────────
    task.result = user_output
    state.awaiting_manual_output = False
    state.pending_manual_task_id = None

    # Ingest the output into the knowledge base so later tasks can retrieve it
    context.retriever.ingest(user_output, source=f"manual_output:{task_id}")

    context.save()
    return (
        f"Manual output for task '{task_id}' accepted and stored.\n"
        f"The output has also been added to the knowledge base for later retrieval.\n"
        f"You may now call mark_task_complete to finalize the task."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Skills — procedural knowledge loaded on demand
# ─────────────────────────────────────────────────────────────────────────────


@function_tool
async def list_skills(ctx: RunContextWrapper[CoworkerContext]) -> str:
    """
    List every available skill with its description and triggers.

    A skill is a reusable procedure (e.g. how to plan an office relocation).
    Call this when you are unsure which skill applies, or when the user asks
    what you can do. The skill catalog is also shown to you automatically, so
    you usually only need this for a refresher or for the full trigger list.
    """
    context = ctx.context
    registry = context.skill_registry
    if registry is None or len(registry) == 0:
        return "No skills are available."

    lines = ["Available skills:\n"]
    for meta in registry.list_descriptions():
        active = " [ACTIVE]" if meta["name"] in context.active_skills else ""
        trig = f"\n      triggers: {', '.join(meta['triggers'])}" if meta["triggers"] else ""
        phase = f"\n      best for phase: {meta['phase_hint']}" if meta["phase_hint"] else ""
        lines.append(f"  • {meta['name']}{active}: {meta['description']}{trig}{phase}")
    return "\n".join(lines)


@function_tool
async def load_skill(ctx: RunContextWrapper[CoworkerContext], skill_name: str) -> str:
    """
    Load a skill's full procedure into your active context.

    Once loaded, the skill body stays available to you (and to the Planner when
    you call create_plan) for the rest of the job, until you call unload_skill.
    Load a matching skill BEFORE create_plan so the plan follows its methodology.

    Args:
        skill_name: The exact name of the skill to load (see list_skills).
    """
    context = ctx.context
    if context.skill_registry is None or len(context.skill_registry) == 0:
        return "Skills are not available in this session."

    try:
        body = context.activate_skill(skill_name)
    except ValueError as exc:
        return f"Could not load skill: {exc}"

    context.save()
    return (
        f"Skill '{skill_name}' is now active. Follow its procedure for the "
        f"relevant tasks. Full procedure:\n\n{body}"
    )


@function_tool
async def unload_skill(ctx: RunContextWrapper[CoworkerContext], skill_name: str) -> str:
    """
    Remove a previously-loaded skill from your active context.

    Use this to free prompt budget once a skill's phase is complete and its
    procedure is no longer needed.

    Args:
        skill_name: The exact name of the skill to unload.
    """
    context = ctx.context
    removed = context.deactivate_skill(skill_name)
    context.save()
    if not removed:
        return f"Skill '{skill_name}' was not active; nothing to unload."
    remaining = ", ".join(context.active_skills) or "(none)"
    return f"Skill '{skill_name}' unloaded. Still active: {remaining}."
