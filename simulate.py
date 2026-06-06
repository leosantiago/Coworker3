"""
simulate.py — Non-interactive end-to-end workflow simulation.

Two modes:
  Normal mode  — uses the real OpenAI API (requires valid API key + credits)
  Dry-run mode — fully scripted, no API calls, runs real tools (code, files, docs)

Usage:
    python simulate.py --dry-run
    python simulate.py --dry-run --job "Analyse a CSV dataset and produce a report"
    python simulate.py                    # real API mode

Dry-run exercises:
  - PlanWithPhases: WorkflowDefinition with three domain phases
  - Plan-approval HITL gate (separate from task-level gates)
  - Manual task output path (task with no tool, requires user to supply outputs)
  - Domain phase advancement between phase groups
  - Per-task HITL gates for code/file/doc operations
  - Rollback demonstration
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from dataclasses import dataclass

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table

console = Console()

# ─────────────────────────────────────────────────────────────────────────────
# Display helpers  (shared between both modes)
# ─────────────────────────────────────────────────────────────────────────────


def section(title: str) -> None:
    console.print()
    console.print(Rule(f"[bold cyan]{title}[/bold cyan]"))
    console.print()


def agent_says(agent: str, message: str) -> None:
    colors = {"Orchestrator": "blue", "Planner": "magenta", "Expert": "green", "System": "dim"}
    color = colors.get(agent, "white")
    console.print(f"[bold {color}]{agent}:[/bold {color}]")
    console.print(Markdown(message))
    console.print()


def user_says(message: str) -> None:
    console.print(f"[bold green]User (simulated):[/bold green] {message}")
    console.print()


def show_plan(plan) -> None:
    has_phases = any(getattr(t, "phase", None) for t in plan.tasks)
    table = Table(show_lines=True, title="Generated Plan")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Description")
    if has_phases:
        table.add_column("Phase", style="magenta")
    table.add_column("Tools")
    table.add_column("Approval", justify="center")
    table.add_column("Depends on")
    for task in plan.tasks:
        row = [
            task.id,
            task.description,
        ]
        if has_phases:
            row.append(getattr(task, "phase", None) or "-")
        row += [
            ", ".join(task.recommended_tools) or "-",
            "[Y]" if task.requires_approval else "-",
            ", ".join(task.dependencies) or "-",
        ]
        table.add_row(*row)
    console.print(table)

    # Show workflow definition if present
    wd = getattr(plan, "workflow_definition", None)
    if wd:
        console.print(f"  [dim]Domain phases: {' -> '.join(wd.phases)}[/dim]")
        console.print()


def show_tool_output(tool_name: str, code: str, output: str) -> None:
    console.print(f"  [dim]>> Tool: {tool_name}[/dim]")
    if code:
        console.print(Syntax(code, "python", theme="monokai", line_numbers=False))
    console.print(Panel(output.strip(), title="[dim]output[/dim]", border_style="dim"))
    console.print()


def show_job_state(state) -> None:
    total = len(state.plan.tasks) if state.plan else 0
    done = len(state.plan.completed_tasks()) if state.plan else 0
    table = Table(title="Final Job State", show_lines=False)
    table.add_column("Field", style="dim")
    table.add_column("Value")
    table.add_row("Job ID", state.job_id)
    table.add_row("Status", state.status.value)
    table.add_row("System Phase", state.workflow_phase.value)
    table.add_row("Progress", f"{done}/{total} tasks complete")
    if state.workflow_definition and state.current_domain_phase:
        table.add_row("Domain Phase", state.current_domain_phase)
    table.add_row("Artifacts", str(len(state.artifacts)))
    table.add_row("HITL decisions", str(len(state.user_decisions)))
    console.print(table)

    # Domain phase summary
    if state.workflow_definition:
        console.print()
        console.print(f"  [dim]{state.domain_phase_summary()}[/dim]")
        console.print()

    if state.plan:
        console.print()
        has_phases = any(getattr(t, "phase", None) for t in state.plan.tasks)
        t2 = Table(title="Task Summary", show_lines=False)
        t2.add_column("ID", style="cyan", no_wrap=True)
        t2.add_column("Description")
        if has_phases:
            t2.add_column("Phase", style="magenta")
        t2.add_column("Status", justify="center")
        markers = {"completed": "[green]done[/green]", "skipped": "[dim]skip[/dim]",
                   "failed": "[red]FAIL[/red]", "pending": "[yellow]wait[/yellow]",
                   "in_progress": "[blue]...[/blue]"}
        for task in state.plan.tasks:
            row = [task.id, task.description]
            if has_phases:
                row.append(getattr(task, "phase", None) or "-")
            row.append(markers.get(task.status.value, task.status.value))
            t2.add_row(*row)
        console.print(t2)

    if state.artifacts:
        console.print()
        t3 = Table(title="Produced Artifacts", show_lines=False)
        t3.add_column("Name", style="cyan")
        t3.add_column("Path")
        for name, path in state.artifacts.items():
            t3.add_row(name, path)
        console.print(t3)

    if state.user_decisions:
        console.print()
        t4 = Table(title="HITL Audit Trail", show_lines=False)
        t4.add_column("Task", style="cyan", no_wrap=True)
        t4.add_column("Decision")
        t4.add_column("Comment")
        t4.add_column("Timestamp")
        for d in state.user_decisions:
            t4.add_row(
                d.get("task_id", "-"),
                d.get("decision", "-"),
                d.get("comment", "-")[:40],
                d.get("timestamp", "-")[:19],
            )
        console.print(t4)


# ─────────────────────────────────────────────────────────────────────────────
# DRY-RUN: null dependencies (no API calls)
# ─────────────────────────────────────────────────────────────────────────────


class _NullRetriever:
    """Drop-in Retriever that makes no API calls — used in dry-run mode."""
    def ingest(self, text, source="unknown"): return 0
    def retrieve(self, query, top_k=5): return []
    def document_count(self): return 0


class _NullExpert:
    """Drop-in ExpertAgent that returns a canned response — no API call."""
    def ingest_knowledge(self, text, source="user"): return 0
    async def answer(self, question, top_k=5):
        return "[DRY RUN] Expert knowledge lookup — no API call made in dry-run mode."
    def knowledge_base_size(self): return 0


def _build_dry_context(job_state):
    """
    Build a CoworkerContext with no external API dependencies.
    Tools (code executor, file manager, document generator) still run for real.
    """
    sys.path.insert(0, ".")
    from config import Config
    from context import CoworkerContext
    from skills.skill_registry import SkillRegistry
    from storage.session_manager import SessionManager
    from tools.code_executor import CodeExecutorTool
    from tools.file_manager import FileManagerTool
    from tools.document_generator import DocumentGeneratorTool

    cfg = Config()
    skill_registry = (
        SkillRegistry.from_directory(cfg.skills_dir)
        if cfg.skills_enabled
        else SkillRegistry([])
    )
    return CoworkerContext(
        config=cfg,
        job_state=job_state,
        session_manager=SessionManager(cfg.sessions_dir),
        retriever=_NullRetriever(),
        code_executor=CodeExecutorTool(timeout=cfg.code_execution_timeout,
                                       max_output_chars=cfg.max_tool_output_chars),
        file_manager=FileManagerTool(workspace_dir=cfg.workspace_dir),
        doc_generator=DocumentGeneratorTool(output_dir=cfg.output_dir),
        planner=None,
        expert=_NullExpert(),
        skill_registry=skill_registry,
    )


# ─────────────────────────────────────────────────────────────────────────────
# DRY-RUN: scripted plan (PlanWithPhases)
# ─────────────────────────────────────────────────────────────────────────────


def _make_scripted_plan():
    from models.plan import Task, WorkflowDefinition, PlanWithPhases
    wd = WorkflowDefinition(phases=["Planning", "Implementation", "Documentation"])
    return PlanWithPhases(
        workflow_definition=wd,
        tasks=[
            Task(
                id="task-1",
                description="Define project requirements and architecture",
                phase="Planning",
                required_inputs=["job description"],
                expected_outputs=["requirements specification"],
                recommended_tools=[],          # no tool — manual output required
                dependencies=[],
                requires_approval=False,
            ),
            Task(
                id="task-2",
                description="Implement Fibonacci module (recursive + memoised)",
                phase="Implementation",
                required_inputs=["requirements specification"],
                expected_outputs=["fibonacci.py in workspace"],
                recommended_tools=["code_executor", "file_manager"],
                dependencies=["task-1"],
                requires_approval=True,
            ),
            Task(
                id="task-3",
                description="Run correctness tests on both implementations",
                phase="Implementation",
                required_inputs=["fibonacci.py"],
                expected_outputs=["test results"],
                recommended_tools=["code_executor"],
                dependencies=["task-2"],
                requires_approval=True,
            ),
            Task(
                id="task-4",
                description="Generate Markdown documentation report",
                phase="Documentation",
                required_inputs=["fibonacci.py", "test results"],
                expected_outputs=["fibonacci_docs.md in output/"],
                recommended_tools=["document_generator"],
                dependencies=["task-2", "task-3"],
                requires_approval=True,
            ),
            Task(
                id="task-5",
                description="Save project summary artifact",
                phase="Documentation",
                required_inputs=["all prior outputs"],
                expected_outputs=["project_summary.md in output/"],
                recommended_tools=["document_generator"],
                dependencies=["task-4"],
                requires_approval=False,
            ),
        ],
    )


# ─────────────────────────────────────────────────────────────────────────────
# DRY-RUN: scripted workflow driver
# ─────────────────────────────────────────────────────────────────────────────

# Actual Python code run by the code_executor tool for each task
_FIBONACCI_IMPL_CODE = """\
from functools import lru_cache


def fibonacci_recursive(n: int) -> int:
    \"\"\"Recursive Fibonacci — simple but O(2^n).\"\"\"
    if n <= 1:
        return n
    return fibonacci_recursive(n - 1) + fibonacci_recursive(n - 2)


@lru_cache(maxsize=None)
def fibonacci_memoised(n: int) -> int:
    \"\"\"Memoised Fibonacci using lru_cache — O(n) time.\"\"\"
    if n <= 1:
        return n
    return fibonacci_memoised(n - 1) + fibonacci_memoised(n - 2)


# Quick sanity check at import time
print("Module loaded.")
print("First 12 values:", [fibonacci_memoised(i) for i in range(12)])
"""

_TEST_CODE = """\
from functools import lru_cache


def fibonacci_recursive(n):
    if n <= 1: return n
    return fibonacci_recursive(n - 1) + fibonacci_recursive(n - 2)


@lru_cache(maxsize=None)
def fibonacci_memoised(n):
    if n <= 1: return n
    return fibonacci_memoised(n - 1) + fibonacci_memoised(n - 2)


CASES = [(0, 0), (1, 1), (2, 1), (3, 2), (5, 5), (8, 21), (10, 55), (15, 610), (20, 6765)]
all_pass = True

for n, expected in CASES:
    r = fibonacci_recursive(n)
    m = fibonacci_memoised(n)
    ok_r = r == expected
    ok_m = m == expected
    status = "PASS" if ok_r and ok_m else "FAIL"
    if not (ok_r and ok_m):
        all_pass = False
    print(f"  [{status}]  fib({n:2d}) = {r:5d}  (recursive)  {m:5d}  (memoised)")

print()
print("Result:", "ALL TESTS PASSED" if all_pass else "SOME TESTS FAILED")
"""

_DOC_CONTENT = """\
## Overview

This module provides two implementations of the Fibonacci sequence:

| Function | Algorithm | Time Complexity | Space Complexity |
|---|---|---|---|
| `fibonacci_recursive` | Naive recursion | O(2^n) | O(n) call stack |
| `fibonacci_memoised`  | Recursion + lru_cache | O(n) | O(n) cache |

## Usage

```python
from fibonacci import fibonacci_recursive, fibonacci_memoised

# Recursive (use only for small n)
print(fibonacci_recursive(10))   # 55

# Memoised (recommended)
print(fibonacci_memoised(40))    # 102334155
```

## Implementation Notes

- `fibonacci_memoised` uses `functools.lru_cache` with `maxsize=None` (unbounded).
- Calling `fibonacci_memoised.cache_clear()` resets the cache between runs.
- `fibonacci_recursive` is intentionally kept unoptimised for educational comparison.

## Test Results

All 9 test cases passed covering: n = 0, 1, 2, 3, 5, 8, 10, 15, 20.
"""

# Simulated user-supplied requirements document (manual output for task-1)
_MANUAL_REQUIREMENTS = """\
## Project Requirements Specification — Fibonacci Module

### Scope
Implement a Python module providing two Fibonacci implementations:
1. Naive recursive (educational, no optimisation)
2. Memoised with `lru_cache` (production-quality, O(n))

### Acceptance Criteria
- Both functions return correct values for n = 0..20
- Module is importable without side effects (except a startup print)
- A test suite covers at least 9 values with explicit PASS/FAIL output

### Architecture
- Single file: `fibonacci.py` in the workspace directory
- No external dependencies beyond the Python standard library
- Documentation generated as `fibonacci_docs.md` in the output directory
"""


async def run_dry_simulation(job_description: str) -> None:
    """
    Drive the full job workflow without any API calls.

    Exercises:
    - PlanWithPhases + WorkflowDefinition (3 domain phases)
    - Plan-approval HITL gate (separate from task gates)
    - Manual task output path (task-1 has no tool)
    - Domain phase advancement between phase groups
    - Per-task HITL gates for code/file/doc operations
    - Rollback demonstration
    """
    sys.path.insert(0, ".")
    from main import create_new_job
    from models.job import JobStatus, SystemPhase
    from models.plan import TaskStatus
    from models.hitl import HitlGate

    console.print(
        Panel(
            "[bold]Coworker3 — Workflow Simulation[/bold]  [dim](DRY RUN)[/dim]\n"
            "[dim]No API calls. Scripted PlanWithPhases + scripted LLM responses.\n"
            "Exercises: domain phases · plan-approval gate · manual output path · real tools.[/dim]",
            expand=False,
        )
    )

    # ── Stage 1: Initialise ──────────────────────────────────────────────────
    section("1 · Job Initialisation")
    user_says(job_description)

    job_state = create_new_job(job_description)
    job_state.status = JobStatus.PLANNING
    ctx = _build_dry_context(job_state)
    ctx.save()

    agent_says("System", f"Session created: `{job_state.job_id}`")

    # ── Stage 2: Planner Agent ───────────────────────────────────────────────
    section("2 · Plan Generation  [Planner Agent — PlanWithPhases]")
    agent_says("Planner",
        "I've decomposed your job into **5 tasks** across **3 domain phases**:\n\n"
        "- **Planning** — gather requirements (manual, no automated tool)\n"
        "- **Implementation** — write and test the Fibonacci module\n"
        "- **Documentation** — generate docs and project summary\n\n"
        "Here is the structured plan:"
    )

    plan = _make_scripted_plan()
    ctx.job_state.plan = plan
    ctx.job_state.workflow_definition = plan.workflow_definition
    ctx.job_state.current_domain_phase = plan.workflow_definition.phases[0]
    ctx.job_state.transition_to(SystemPhase.PLANNING)
    ctx.job_state.transition_to(SystemPhase.AWAITING_PLAN_APPROVAL)
    # Open plan-approval gate (distinct from per-task gates)
    ctx.job_state.awaiting_hitl_approval = True
    ctx.job_state.pending_gate_id = "plan-approval"
    ctx.save()

    show_plan(plan)

    agent_says("Orchestrator",
        "The Planner produced a 5-task plan organised into 3 domain phases. "
        "**task-1** (Planning phase) has no automated tool — the system will pause "
        "and ask you to supply the requirements document before proceeding.\n\n"
        "**Do you approve this plan?**"
    )

    # ── Stage 3: Plan approval ────────────────────────────────────────────────
    section("3 · Plan Approval  [simulated user]")

    console.print(Panel(
        "[bold yellow]PLAN APPROVAL REQUIRED[/bold yellow]  (gate: plan-approval)\n\n"
        "Review the plan above then:\n"
        "  /approve          — accept the plan and start execution\n"
        "  /reject [comment] — send back for revision",
        border_style="yellow",
    ))
    console.print()

    user_says("/approve  — Phases look sensible, proceed!")

    ctx.job_state.awaiting_hitl_approval = False
    ctx.job_state.pending_gate_id = None
    ctx.job_state.transition_to(SystemPhase.EXECUTING)
    ctx.job_state.status = JobStatus.IN_PROGRESS
    ctx.save()

    agent_says("Orchestrator",
        "Plan approved. Starting execution at the **Planning** phase.\n\n"
        "I will request your approval before each significant automated step, "
        "and pause for manual input where no tool is available."
    )

    # ── Stage 4: Planning phase ───────────────────────────────────────────────
    section("4 · Phase 1 — Planning")

    console.print(f"  [dim]Current domain phase: "
                  f"{ctx.job_state.current_domain_phase}[/dim]\n")

    # ----- task-1 (manual output) -----
    task1 = plan.get_task("task-1")
    task1.status = TaskStatus.IN_PROGRESS

    agent_says("Orchestrator",
        "**Starting task-1**: Define project requirements and architecture.\n\n"
        "This task has no automated tool — there is no way to generate requirements "
        "without your input. I will pause execution and ask you to supply the output."
    )

    # Simulate request_manual_task_output
    ctx.job_state.awaiting_manual_output = True
    ctx.job_state.pending_manual_task_id = "task-1"
    ctx.save()

    console.print(Panel(
        "[bold yellow]MANUAL INPUT REQUIRED[/bold yellow]  (task-1)\n\n"
        "The Orchestrator cannot automate this task.\n"
        "Please provide the output for:\n\n"
        "  **Define project requirements and architecture**\n\n"
        "Expected outputs:\n"
        "  • requirements specification\n\n"
        "Type your response at the prompt, or paste a document.",
        border_style="yellow",
    ))
    console.print()

    console.print("[dim][SIMULATION] User pastes a requirements document...[/dim]")
    user_says("(pastes requirements document — see below)")
    console.print(Panel(
        _MANUAL_REQUIREMENTS.strip(),
        title="[dim]User-supplied requirements[/dim]",
        border_style="dim",
    ))
    console.print()

    # Simulate submit_manual_output: validate and store
    user_output = _MANUAL_REQUIREMENTS
    validation_words = ["requirements", "specification"]
    missing = [w for w in validation_words if w.lower() not in user_output.lower()]
    if missing:
        agent_says("Orchestrator",
            f"Warning: expected keywords not found: {missing}. "
            "Please supplement your response."
        )
    else:
        # Store result and clear manual-output block
        task1.result = user_output.strip()
        ctx.job_state.awaiting_manual_output = False
        ctx.job_state.pending_manual_task_id = None
        # Ingest into knowledge base
        ctx.retriever.ingest(user_output, source="task-1-manual-output")
        task1.status = TaskStatus.COMPLETED
        ctx.job_state.completed_steps.append("task-1")
        ctx.save()

        agent_says("Orchestrator",
            "Manual output received and validated. "
            "Requirements ingested into the knowledge base.\n\n"
            "task-1 complete. Advancing to the **Implementation** phase."
        )

    # Advance domain phase: Planning -> Implementation
    next_phase = ctx.job_state.advance_domain_phase()
    ctx.save()

    console.print(f"  [magenta]Domain phase: Planning -> {next_phase}[/magenta]\n")
    console.print(f"  [dim]{ctx.job_state.domain_phase_summary()}[/dim]\n")

    # ── Stage 5: Implementation phase ────────────────────────────────────────
    section("5 · Phase 2 — Implementation")

    # ----- task-2 -----
    task2 = plan.get_task("task-2")
    task2.status = TaskStatus.IN_PROGRESS

    agent_says("Orchestrator",
        "**Starting task-2**: Implement the Fibonacci module.\n\n"
        "Writing and executing Python code for both implementations..."
    )

    result2a = ctx.code_executor.run(_FIBONACCI_IMPL_CODE)
    show_tool_output("code_executor", _FIBONACCI_IMPL_CODE, result2a.output)

    result2b = ctx.file_manager.write("fibonacci.py", _FIBONACCI_IMPL_CODE)
    console.print(f"  [dim]>> Tool: file_manager.write  ->  {result2b.output}[/dim]\n")

    ctx.job_state.artifacts["fibonacci.py"] = f"{ctx.config.workspace_dir}/fibonacci.py"
    task2.result = "Fibonacci module implemented and saved to workspace/fibonacci.py"

    # Post-execution review gate
    gate2 = HitlGate(task_id="task-2",
                     task_description=task2.description,
                     proposed_action="Review output of: Implement Fibonacci module")
    ctx.pending_gate = gate2
    ctx.job_state.awaiting_hitl_approval = True
    ctx.job_state.pending_gate_id = "task-2"
    ctx.job_state.transition_to(SystemPhase.AWAITING_TASK_APPROVAL)
    ctx.save()

    agent_says("Orchestrator",
        "task-2 output shown above. `fibonacci.py` saved to workspace. "
        "Output confirms first 12 values are correct.\n\n"
        "**Does the output meet your expectations?**"
    )
    console.print(Panel(
        f"[bold yellow]REVIEW REQUIRED[/bold yellow]  (task-2)\n"
        f"Task:   {task2.description}\n\n"
        f"  /approve           — accept this output and continue\n"
        f"  /reject [comment]  — reject and describe what needs to change",
        border_style="yellow",
    ))
    console.print()

    console.print("[dim][SIMULATION] User types: /approve[/dim]")
    user_says("/approve")
    ctx.job_state.awaiting_hitl_approval = False
    ctx.job_state.pending_gate_id = None
    ctx.pending_gate = None
    ctx.job_state.transition_to(SystemPhase.EXECUTING)
    ctx.job_state.record_decision("task-2", "approved", "auto-approved in dry-run")
    task2.status = TaskStatus.COMPLETED
    ctx.job_state.completed_steps.append("task-2")
    ctx.save()

    agent_says("Orchestrator", "task-2 approved and complete.")

    # ----- task-3 -----
    task3 = plan.get_task("task-3")
    task3.status = TaskStatus.IN_PROGRESS

    agent_says("Orchestrator", "**Starting task-3**: Running correctness tests...")

    result3 = ctx.code_executor.run(_TEST_CODE)
    show_tool_output("code_executor", _TEST_CODE, result3.output)

    task3.result = result3.output.strip().splitlines()[-1] if result3.output else "Tests complete"

    # Post-execution review gate
    gate3 = HitlGate(task_id="task-3",
                     task_description=task3.description,
                     proposed_action="Review test results")
    ctx.pending_gate = gate3
    ctx.job_state.awaiting_hitl_approval = True
    ctx.job_state.pending_gate_id = "task-3"
    ctx.job_state.transition_to(SystemPhase.AWAITING_TASK_APPROVAL)
    ctx.save()

    agent_says("Orchestrator",
        "task-3 output shown above. All 9 test cases passed for both implementations.\n\n"
        "**Does the test output look correct?**"
    )
    console.print(Panel(
        f"[bold yellow]REVIEW REQUIRED[/bold yellow]  (task-3)\n"
        f"Task:   {task3.description}\n\n"
        f"  /approve           — accept and continue\n"
        f"  /reject [comment]  — reject and describe what needs to change",
        border_style="yellow",
    ))
    console.print()

    console.print("[dim][SIMULATION] User types: /approve[/dim]")
    user_says("/approve")
    ctx.job_state.awaiting_hitl_approval = False
    ctx.job_state.pending_gate_id = None
    ctx.pending_gate = None
    ctx.job_state.transition_to(SystemPhase.EXECUTING)
    ctx.job_state.record_decision("task-3", "approved", "auto-approved in dry-run")
    task3.status = TaskStatus.COMPLETED
    ctx.job_state.completed_steps.append("task-3")
    ctx.save()

    agent_says("Orchestrator",
        "task-3 approved and complete. Advancing to the **Documentation** phase."
    )

    # Advance domain phase: Implementation -> Documentation
    next_phase = ctx.job_state.advance_domain_phase()
    ctx.save()

    console.print(f"  [magenta]Domain phase: Implementation -> {next_phase}[/magenta]\n")
    console.print(f"  [dim]{ctx.job_state.domain_phase_summary()}[/dim]\n")

    # ── Stage 6: Documentation phase ─────────────────────────────────────────
    section("6 · Phase 3 — Documentation")

    # ----- task-4 -----
    task4 = plan.get_task("task-4")
    task4.status = TaskStatus.IN_PROGRESS

    agent_says("Orchestrator", "**Starting task-4**: Generating documentation...")

    result4 = ctx.doc_generator.generate(
        title="Fibonacci Module — Documentation",
        content=_DOC_CONTENT,
        filename="fibonacci_docs.md",
        metadata={"job_id": ctx.job_state.job_id, "status": "generated in dry-run"},
    )
    console.print(f"  [dim]>> Tool: document_generator[/dim]")
    console.print(Panel(result4.output[:400], title="[dim]output[/dim]", border_style="dim"))
    console.print()

    ctx.job_state.artifacts["fibonacci_docs.md"] = f"{ctx.config.output_dir}/fibonacci_docs.md"
    task4.result = "Documentation saved to output/fibonacci_docs.md"

    # Post-execution review gate
    gate4 = HitlGate(task_id="task-4",
                     task_description=task4.description,
                     proposed_action="Review generated documentation")
    ctx.pending_gate = gate4
    ctx.job_state.awaiting_hitl_approval = True
    ctx.job_state.pending_gate_id = "task-4"
    ctx.job_state.transition_to(SystemPhase.AWAITING_TASK_APPROVAL)
    ctx.save()

    agent_says("Orchestrator",
        "Documentation generated and saved to `output/fibonacci_docs.md`.\n\n"
        "**Does the documentation look correct?**"
    )
    console.print(Panel(
        f"[bold yellow]REVIEW REQUIRED[/bold yellow]  (task-4)\n"
        f"Task:   {task4.description}\n\n"
        f"  /approve           — accept and continue\n"
        f"  /reject [comment]  — reject and describe what needs to change",
        border_style="yellow",
    ))
    console.print()

    console.print("[dim][SIMULATION] User types: /approve[/dim]")
    user_says("/approve")
    ctx.job_state.awaiting_hitl_approval = False
    ctx.job_state.pending_gate_id = None
    ctx.pending_gate = None
    ctx.job_state.transition_to(SystemPhase.EXECUTING)
    ctx.job_state.record_decision("task-4", "approved", "auto-approved in dry-run")
    task4.status = TaskStatus.COMPLETED
    ctx.job_state.completed_steps.append("task-4")
    ctx.save()

    agent_says("Orchestrator", "task-4 approved and complete. Documentation saved to `output/fibonacci_docs.md`.")

    # ----- task-5 (no approval needed) -----
    task5 = plan.get_task("task-5")
    task5.status = TaskStatus.IN_PROGRESS

    agent_says("Orchestrator",
        "**Starting task-5**: Save project summary. "
        "This task is marked safe — no approval gate required."
    )

    summary_content = (
        f"## Job\n\n{job_description}\n\n"
        f"## Session\n\n`{ctx.job_state.job_id}`\n\n"
        f"## Domain Phases Traversed\n\n"
        + "\n".join(f"- {p}" for p in plan.workflow_definition.phases)
        + "\n\n## Tasks Completed\n\n"
        + "\n".join(
            f"- **{t.id}** [{t.phase}]: {t.description} — {t.result}"
            for t in plan.tasks[:4]
        )
        + "\n\n## Artifacts\n\n"
        + "\n".join(f"- `{name}`: {path}" for name, path in ctx.job_state.artifacts.items())
    )

    result5 = ctx.doc_generator.generate(
        title="Project Summary",
        content=summary_content,
        filename="project_summary.md",
    )
    ctx.job_state.artifacts["project_summary.md"] = f"{ctx.config.output_dir}/project_summary.md"
    task5.status = TaskStatus.COMPLETED
    task5.result = "Project summary saved to output/project_summary.md"
    ctx.job_state.completed_steps.append("task-5")
    ctx.job_state.status = JobStatus.COMPLETED
    ctx.job_state.transition_to(SystemPhase.COMPLETED)
    ctx.save()

    agent_says("Orchestrator", "task-5 complete. Project summary saved.")

    # ── Stage 7: Completion ───────────────────────────────────────────────────
    section("7 · Job Complete")
    agent_says("Orchestrator",
        "All 5 tasks completed across 3 domain phases. Here is what was accomplished:\n\n"
        "**Planning phase**\n"
        "1. **requirements specification** — manually provided and ingested into knowledge base\n\n"
        "**Implementation phase**\n"
        "2. **fibonacci.py** — Python module with recursive and memoised implementations\n"
        "3. **Tests** — 9 test cases, all passed for both functions\n\n"
        "**Documentation phase**\n"
        "4. **fibonacci_docs.md** — Full Markdown documentation with usage examples\n"
        "5. **project_summary.md** — Project summary with session and artifact index\n\n"
        "The session is persisted and can be resumed at any time:\n"
        f"`python main.py --load {ctx.job_state.job_id}`"
    )

    # ── Stage 8: Rollback demo ────────────────────────────────────────────────
    section("8 · Rollback Demo  [state reversion]")
    agent_says("System",
        "Demonstrating workflow reversion: rolling back to task-3 "
        "(re-run tests with different parameters).\n\n"
        "Note: rollback also resets the domain phase to the rolled-back task's phase."
    )
    user_says("/rollback task-3")

    ctx.job_state.rollback_to_task("task-3")
    ctx.save()

    console.print("[dim]State after rollback:[/dim]")
    rb_table = Table(show_lines=False)
    rb_table.add_column("Task", style="cyan")
    rb_table.add_column("Phase", style="magenta")
    rb_table.add_column("Status after rollback")
    for t in plan.tasks:
        rb_table.add_row(t.id, getattr(t, "phase", "-") or "-", t.status.value)
    console.print(rb_table)
    console.print()

    console.print(f"  [dim]Domain phase reset to: "
                  f"{ctx.job_state.current_domain_phase}[/dim]\n")

    agent_says("Orchestrator",
        "Rolled back to task-3. Tasks 3, 4, and 5 have been reset to PENDING. "
        "Task-1 and task-2 results are preserved.\n\n"
        "The domain phase has reverted to **Implementation**.\n\n"
        "You can now modify inputs, re-run the tests with different parameters, "
        "or regenerate the documentation. Type `/approve` to re-execute task-3."
    )

    # ── Stage 9: Final state ──────────────────────────────────────────────────
    section("9 · Final Job State")
    show_job_state(ctx.job_state)

    console.print()
    console.print(f"[green]Session saved:[/green] sessions/{ctx.job_state.job_id}.json")
    console.print(f"[dim]Resume: python main.py --load {ctx.job_state.job_id}[/dim]")
    console.print()
    console.print("[dim]Workspace files:[/dim]")
    console.print(ctx.file_manager.list_files().output)


# ─────────────────────────────────────────────────────────────────────────────
# DRY-RUN: skill-driven planning simulation (no API calls)
# ─────────────────────────────────────────────────────────────────────────────


# Scripted relocation plan — what the Planner WOULD return once the office
# relocation skill is loaded. Mirrors the 6 phases from the skill methodology.
def _make_scripted_relocation_plan():
    from models.plan import Task, WorkflowDefinition, PlanWithPhases
    wd = WorkflowDefinition(
        phases=["Preparation", "Infrastructure Setup", "Packing And Logistics",
                "Physical Move", "Go-Live", "Closure"]
    )
    return PlanWithPhases(
        workflow_definition=wd,
        tasks=[
            Task(id="task-1", description="Confirm move date and sign lease",
                 phase="Preparation", expected_outputs=["signed lease", "confirmed move-in date"],
                 recommended_tools=[], dependencies=[], requires_approval=True),
            Task(id="task-2", description="Notify all employees of the relocation",
                 phase="Preparation", expected_outputs=["employee announcement"],
                 recommended_tools=["document_generator"], dependencies=["task-1"],
                 requires_approval=True),
            Task(id="task-3", description="Validate VPN at the new site (ADVANCED IT)",
                 phase="Infrastructure Setup", expected_outputs=["VPN validation results"],
                 recommended_tools=["code_executor"], dependencies=["task-1"],
                 requires_approval=True),
            Task(id="task-4", description="Produce the relocation closure report",
                 phase="Closure", expected_outputs=["closure_report.md"],
                 recommended_tools=["document_generator"], dependencies=["task-3"],
                 requires_approval=False),
        ],
    )


_VPN_TEST_CODE = """\
# Simulated VPN reachability check at the new office site.
sites = {"gw-velazquez-25": 18, "dns-primary": 9, "file-server": 22}
print("VPN connectivity check (new site):")
all_ok = True
for host, latency_ms in sites.items():
    ok = latency_ms < 50
    all_ok = all_ok and ok
    print(f"  [{'OK ' if ok else 'FAIL'}] {host:20s} {latency_ms:3d} ms")
print()
print("Result:", "VPN READY" if all_ok else "VPN DEGRADED")
"""


async def run_skill_dry_simulation(job_description: str, skill_name: str) -> None:
    """
    Demonstrate the SKILL-DRIVEN planning path without any API calls.

    Shows, in order:
      1. The Option-B skill catalog the Orchestrator sees every turn.
      2. load_skill activating a procedure (mechanics, not an LLM).
      3. The skill body now present in the Orchestrator's dynamic instructions.
      4. The same body reaching the Planner's prompt (what shapes the plan).
      5. A scripted relocation plan + a couple of real tool executions, proving
         the downstream flow is unchanged.
    """
    sys.path.insert(0, ".")
    from main import create_new_job
    from models.job import JobStatus, SystemPhase
    from models.plan import TaskStatus
    from models.hitl import HitlGate
    from coworker_agents.orchestrator import _build_instructions
    from coworker_agents.planner import PlannerAgent

    console.print(Panel(
        "[bold]Coworker3 — Skill-Driven Planning[/bold]  [dim](DRY RUN)[/dim]\n"
        f"[dim]No API calls. Demonstrates the skills system end to end with the "
        f"'{skill_name}' skill.[/dim]",
        expand=False,
    ))

    # ── Stage 1: Initialise + show the catalog ───────────────────────────────
    section("1 · Job Initialisation")
    user_says(job_description)
    job_state = create_new_job(job_description)
    job_state.status = JobStatus.PLANNING
    ctx = _build_dry_context(job_state)
    ctx.save()
    agent_says("System", f"Session created: `{job_state.job_id}`")

    if ctx.skill_registry is None or skill_name not in ctx.skill_registry:
        available = ", ".join(ctx.skill_registry.names()) if ctx.skill_registry else "(none)"
        console.print(f"[red]Skill {skill_name!r} not found. Available: {available}[/red]")
        return

    section("2 · Skill Discovery  [Option-B catalog, injected every turn]")
    agent_says("System",
        "The Orchestrator's instructions automatically include this skill "
        "catalog — no tool call needed to discover what's available:")
    console.print(Panel(ctx.skill_registry.render_catalog(),
                        title="[dim]injected into every system prompt[/dim]",
                        border_style="dim"))
    console.print()

    # ── Stage 2: Orchestrator loads the matching skill ───────────────────────
    section("3 · load_skill  [Orchestrator activates the procedure]")
    matches = ctx.skill_registry.find_by_trigger(job_description)
    match_note = (f"trigger match → {matches[0].name}" if matches
                  else "no trigger match; loading by name")
    agent_says("Orchestrator",
        f"This job looks like an office relocation ({match_note}). "
        f"I'll load the **{skill_name}** skill before planning so the plan "
        f"follows the established methodology.")
    body = ctx.activate_skill(skill_name)
    ctx.save()
    console.print(f"  [green]>> load_skill({skill_name!r}) — {len(body)} chars activated[/green]")
    console.print(f"  [dim]active_skills: {list(ctx.active_skills)} | "
                  f"persisted on job_state: {ctx.job_state.active_skill_names}[/dim]\n")

    # ── Stage 3: Prove the body reaches both prompts ─────────────────────────
    section("4 · Where the skill goes  [the two injection points]")

    class _W:  # minimal RunContextWrapper stand-in
        context = ctx
    instructions = _build_instructions(_W(), object())
    has_catalog = "AVAILABLE SKILLS" in instructions
    has_body = "ACTIVE SKILL PROCEDURES" in instructions and "Phase 6 — Closure" in instructions
    console.print(f"  Orchestrator dynamic instructions → catalog: "
                  f"[{'green' if has_catalog else 'red'}]{has_catalog}[/] · "
                  f"full procedure: [{'green' if has_body else 'red'}]{has_body}[/]")

    planner = PlannerAgent.__new__(PlannerAgent)
    planner_prompt = planner._compose_prompt(
        job_description, rag_context=None, skill_bodies=list(ctx.active_skills.values()))
    in_planner = "ACTIVE SKILL PROCEDURES" in planner_prompt and "Infrastructure Setup" in planner_prompt
    console.print(f"  Planner prompt (create_plan) → carries procedure: "
                  f"[{'green' if in_planner else 'red'}]{in_planner}[/]\n")
    console.print(Panel(planner_prompt[:600] + "\n[...]",
                        title="[dim]Planner prompt head (skill-prefixed)[/dim]",
                        border_style="dim"))
    console.print()

    # ── Stage 4: Plan (scripted) + approval ──────────────────────────────────
    section("5 · Plan Generation  [skill-shaped — 6 relocation phases]")
    plan = _make_scripted_relocation_plan()
    ctx.job_state.plan = plan
    ctx.job_state.workflow_definition = plan.workflow_definition
    ctx.job_state.current_domain_phase = plan.workflow_definition.phases[0]
    ctx.job_state.transition_to(SystemPhase.PLANNING)
    ctx.job_state.transition_to(SystemPhase.AWAITING_PLAN_APPROVAL)
    ctx.job_state.awaiting_hitl_approval = True
    ctx.job_state.pending_gate_id = "plan-approval"
    ctx.save()
    show_plan(plan)
    agent_says("Orchestrator",
        "The plan follows the loaded methodology: the 6 relocation phases, with "
        "the ADVANCED-IT VPN-validation task included. **Do you approve?**")
    user_says("/approve")
    ctx.job_state.awaiting_hitl_approval = False
    ctx.job_state.pending_gate_id = None
    ctx.job_state.transition_to(SystemPhase.EXECUTING)
    ctx.job_state.status = JobStatus.IN_PROGRESS
    ctx.save()

    # ── Stage 5: Execute one manual-output + one code + one doc task ──────────
    section("6 · Execution  [manual output · tool · doc — abridged]")

    # task-1 manual output (no tool)
    t1 = plan.get_task("task-1")
    t1.status = TaskStatus.IN_PROGRESS
    agent_says("Orchestrator",
        "**task-1** (Confirm move date) has no automated tool — pausing for your input.")
    manual = ("Lease signed. Confirmed move-in date: 2026-07-15. "
              "Landlord reference VLZ-25-2026-0714.")
    user_says(f"(provides) {manual}")
    t1.result = manual
    ctx.retriever.ingest(manual, source="manual_output:task-1")
    t1.status = TaskStatus.COMPLETED
    ctx.job_state.completed_steps.append("task-1")
    ctx.save()
    agent_says("Orchestrator", "Manual output stored and ingested. task-1 complete.")

    # task-3 code execution (skip task-2 doc for brevity in narration)
    plan.get_task("task-2").status = TaskStatus.COMPLETED
    ctx.job_state.completed_steps.append("task-2")
    ctx.job_state.advance_domain_phase()  # -> Infrastructure Setup
    t3 = plan.get_task("task-3")
    t3.status = TaskStatus.IN_PROGRESS
    agent_says("Orchestrator", "**task-3**: Validating VPN at the new site...")
    res = ctx.code_executor.run(_VPN_TEST_CODE)
    show_tool_output("code_executor", _VPN_TEST_CODE, res.output)
    t3.result = res.output.strip().splitlines()[-1] if res.output else "done"
    t3.status = TaskStatus.COMPLETED
    ctx.job_state.completed_steps.append("task-3")
    ctx.save()
    agent_says("Orchestrator", "VPN validated. task-3 complete.")

    # task-4 closure doc
    for p in ("Packing And Logistics", "Physical Move", "Go-Live", "Closure"):
        if ctx.job_state.current_domain_phase != p:
            ctx.job_state.advance_domain_phase()
    t4 = plan.get_task("task-4")
    t4.status = TaskStatus.IN_PROGRESS
    agent_says("Orchestrator", "**task-4**: Generating the closure report...")
    doc = ctx.doc_generator.generate(
        title="Office Relocation — Closure Report",
        content=("## Summary\n\nRelocation to Calle Velázquez 25 completed.\n\n"
                 f"- Move-in: 2026-07-15\n- VPN: validated\n- Phases: "
                 f"{' → '.join(plan.workflow_definition.phases)}\n"),
        filename="closure_report.md",
    )
    console.print(f"  [dim]>> document_generator[/dim]")
    console.print(Panel(doc.output[:300], title="[dim]output[/dim]", border_style="dim"))
    ctx.job_state.artifacts["closure_report.md"] = f"{ctx.config.output_dir}/closure_report.md"
    t4.status = TaskStatus.COMPLETED
    ctx.job_state.completed_steps.append("task-4")
    ctx.job_state.status = JobStatus.COMPLETED
    ctx.job_state.transition_to(SystemPhase.COMPLETED)
    ctx.save()
    agent_says("Orchestrator",
        "task-4 complete. Relocation job finished — the plan and execution were "
        f"driven by the **{skill_name}** skill throughout.")

    # ── Stage 6: Final state ─────────────────────────────────────────────────
    section("7 · Final Job State")
    show_job_state(ctx.job_state)
    console.print()
    console.print(f"[dim]Active skills persisted on session: "
                  f"{ctx.job_state.active_skill_names}[/dim]")
    console.print(f"[green]Session saved:[/green] sessions/{ctx.job_state.job_id}.json")


# ─────────────────────────────────────────────────────────────────────────────
# REAL-API simulation (original mode)
# ─────────────────────────────────────────────────────────────────────────────


def _patch_hitl_auto_approve(ctx):
    original_save = ctx.save
    def _intercepted_save():
        original_save()
        if ctx.job_state.awaiting_hitl_approval and ctx.pending_gate:
            gate = ctx.pending_gate
            console.print(f"  [dim][SIMULATION] Auto-approving gate {gate.gate_id} for {gate.task_id!r}[/dim]")
            ctx.job_state.awaiting_hitl_approval = False
            ctx.job_state.pending_gate_id = None
            ctx.job_state.record_decision(gate.task_id, "approved", "[auto-approved]")
            ctx.pending_gate = None
            original_save()
    ctx.save = _intercepted_save


@dataclass
class _Turn:
    """One exchange in the conversation log."""
    stage: str
    user_msg: str
    assistant_msg: str
    tool_calls: list[str]


def _extract_tool_calls(history_before: list, history_after: list) -> list[str]:
    """Diff two history snapshots to find tool calls made in between."""
    calls = []
    new_entries = history_after[len(history_before):]
    for entry in new_entries:
        content = entry.get("content", [])
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                name = block.get("name", "?")
                inp = block.get("input", {})
                # Show first meaningful input param
                first_val = next(iter(inp.values()), "") if inp else ""
                if isinstance(first_val, str) and len(first_val) > 60:
                    first_val = first_val[:60] + "..."
                calls.append(f"{name}({first_val!r})" if first_val else name)
    return calls


def show_conversation_log(turns: list[_Turn]) -> None:
    """Render the full conversation as a clean interaction transcript."""
    section("Detailed Interaction Log")
    for i, turn in enumerate(turns, 1):
        # Stage header
        console.print(f"[bold cyan]Turn {i}[/bold cyan]  [dim]{turn.stage}[/dim]")
        console.print()

        # User
        console.print("[bold green]  User:[/bold green]")
        for line in turn.user_msg.strip().splitlines():
            console.print(f"    {line}")
        console.print()

        # Tool calls (if any)
        if turn.tool_calls:
            console.print("  [dim]Tools called:[/dim]")
            for call in turn.tool_calls:
                console.print(f"    [dim]>> {call}[/dim]")
            console.print()

        # Assistant
        console.print("[bold blue]  Orchestrator:[/bold blue]")
        console.print(Markdown("\n".join("    " + l for l in turn.assistant_msg.strip().splitlines())))
        console.print()
        console.print(Rule(style="dim"))
        console.print()


async def run_live_simulation(job_description: str) -> None:
    sys.path.insert(0, ".")
    from config import config as cfg
    from main import build_system, create_new_job
    from models.job import SystemPhase

    if cfg.openai_api_key:
        os.environ["OPENAI_API_KEY"] = cfg.openai_api_key

    console.print(Panel(
        "[bold]Coworker3 — Workflow Simulation[/bold]\n"
        "[dim]HITL gates are auto-approved. All calls use the real OpenAI API.[/dim]",
        expand=False,
    ))

    turns: list[_Turn] = []

    async def exchange(stage: str, user_msg: str, status_msg: str) -> str:
        """Send one message, record the turn, return the assistant response."""
        hist_before = list(ctx.conversation_history)
        with console.status(f"[dim]{status_msg}[/dim]"):
            response = await orchestrator.process_message(user_msg, ctx)
        tool_calls = _extract_tool_calls(hist_before, ctx.conversation_history)
        turns.append(_Turn(stage=stage, user_msg=user_msg,
                           assistant_msg=response, tool_calls=tool_calls))
        return response

    section("1 · Job Initialisation")
    user_says(job_description)
    job_state = create_new_job(job_description)
    ctx, orchestrator = build_system(job_state)
    _patch_hitl_auto_approve(ctx)
    agent_says("System", f"Session created: `{job_state.job_id}`")

    section("2 · Plan Generation  (Planner Agent)")
    t0 = time.time()
    response = await exchange(
        "Plan Generation",
        f"My job is: {job_description}. Generate a plan and present it.",
        "Planner Agent decomposing the job...",
    )
    elapsed = time.time() - t0
    agent_says("Orchestrator", response)
    if ctx.job_state.plan:
        show_plan(ctx.job_state.plan)
        console.print(f"[dim]Plan generated in {elapsed:.1f}s[/dim]")

    section("3 · Plan Approval  (simulated user)")
    user_says("Looks good! Please proceed.")
    response = await exchange(
        "Plan Approval",
        "The plan is approved. Start executing the tasks one by one.",
        "Processing approval...",
    )
    agent_says("Orchestrator", response)
    if ctx.job_state.workflow_phase.value not in ("executing", "completed"):
        try:
            ctx.job_state.transition_to(SystemPhase.EXECUTING)
            ctx.save()
        except ValueError:
            pass

    section("4 · Task Execution  (Orchestrator + Tools)")
    for turn_n in range(20):
        if not ctx.job_state.plan or ctx.job_state.plan.is_complete():
            break
        current = ctx.job_state.plan.current_task()
        if not current:
            break
        console.print(f"[dim]--- Turn {turn_n+1}: [{current.id}] {current.description[:60]}[/dim]")
        user_msg = (f"Execute task {current.id}: {current.description}. "
                    f"Request approval if needed, execute, then mark complete.")
        response = await exchange(
            f"Execute {current.id}",
            user_msg,
            f"Working on {current.id}...",
        )
        agent_says("Orchestrator", response)
        updated = ctx.job_state.plan.get_task(current.id)
        if updated and updated.status.value != "completed":
            response = await exchange(
                f"Continue {current.id} (post-approval)",
                "Gate was approved. Please proceed with execution.",
                "Continuing...",
            )
            if response.strip():
                agent_says("Orchestrator", response)

    section("5 · Job Completion")
    response = await exchange(
        "Completion Summary",
        "Provide a final completion summary of everything accomplished.",
        "Generating summary...",
    )
    agent_says("Orchestrator", response)

    section("6 · Final Job State")
    show_job_state(ctx.job_state)
    console.print(f"\n[green]Session saved: sessions/{ctx.job_state.job_id}.json[/green]")
    console.print(f"[dim]Resume: python main.py --load {ctx.job_state.job_id}[/dim]")

    # ── Detailed interaction log ─────────────────────────────────────────────
    show_conversation_log(turns)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_JOB = (
    "Write a Python module with a Fibonacci function (recursive + memoised), "
    "run tests to verify correctness, and produce a Markdown documentation report."
)

DEFAULT_SKILL_JOB = (
    "Plan an office relocation: move our Madrid office to Calle Velázquez 25 "
    "(MEDIUM, ~60 employees, ADVANCED IT, FIXED_DATE 2026-07-15, HYBRID remote)."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Coworker3 workflow simulation")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run without any API calls (scripted PlanWithPhases + real tools)")
    parser.add_argument("--job", default=None,
                        help="Job description to simulate")
    parser.add_argument("--skill", nargs="?", const="plan_office_relocation", default=None,
                        metavar="SKILL_NAME",
                        help="Run the skill-driven planning simulation. Optionally name a "
                             "skill (default: plan_office_relocation). Combine with --dry-run "
                             "for a no-API demo; without --dry-run the real Orchestrator drives it.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.skill:
        job = args.job or DEFAULT_SKILL_JOB
        if args.dry_run:
            asyncio.run(run_skill_dry_simulation(job, args.skill))
        else:
            # Live mode: build_system already wires the SkillRegistry, so the real
            # Orchestrator sees the catalog and can call load_skill itself.
            asyncio.run(run_live_simulation(job))
    elif args.dry_run:
        asyncio.run(run_dry_simulation(args.job or DEFAULT_JOB))
    else:
        asyncio.run(run_live_simulation(args.job or DEFAULT_JOB))
