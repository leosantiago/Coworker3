"""
simulate.py — Non-interactive end-to-end workflow simulation.

Two modes:
  Normal mode  — uses the real OpenAI API (requires valid API key + credits)
  Dry-run mode — fully scripted, no API calls, runs real tools (code, files, docs)

Usage:
    python simulate.py --dry-run
    python simulate.py --dry-run --job "Analyse a CSV dataset and produce a report"
    python simulate.py                    # real API mode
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
    table = Table(show_lines=True, title="Generated Plan")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Description")
    table.add_column("Tools")
    table.add_column("Approval", justify="center")
    table.add_column("Depends on")
    for task in plan.tasks:
        table.add_row(
            task.id,
            task.description,
            ", ".join(task.recommended_tools) or "-",
            "[Y]" if task.requires_approval else "-",
            ", ".join(task.dependencies) or "-",
        )
    console.print(table)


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
    table.add_row("Phase", state.workflow_phase.value)
    table.add_row("Progress", f"{done}/{total} tasks complete")
    table.add_row("Artifacts", str(len(state.artifacts)))
    table.add_row("HITL decisions", str(len(state.user_decisions)))
    console.print(table)

    if state.plan:
        console.print()
        t2 = Table(title="Task Summary", show_lines=False)
        t2.add_column("ID", style="cyan", no_wrap=True)
        t2.add_column("Description")
        t2.add_column("Status", justify="center")
        markers = {"completed": "[green]done[/green]", "skipped": "[dim]skip[/dim]",
                   "failed": "[red]FAIL[/red]", "pending": "[yellow]wait[/yellow]",
                   "in_progress": "[blue]...[/blue]"}
        for task in state.plan.tasks:
            t2.add_row(task.id, task.description, markers.get(task.status.value, task.status.value))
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
    from storage.session_manager import SessionManager
    from tools.code_executor import CodeExecutorTool
    from tools.file_manager import FileManagerTool
    from tools.document_generator import DocumentGeneratorTool

    cfg = Config()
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
    )


# ─────────────────────────────────────────────────────────────────────────────
# DRY-RUN: scripted plan
# ─────────────────────────────────────────────────────────────────────────────


def _make_scripted_plan():
    from models.plan import Plan, Task
    return Plan(tasks=[
        Task(
            id="task-1",
            description="Implement Fibonacci module (recursive + memoised)",
            required_inputs=["job description"],
            expected_outputs=["fibonacci.py in workspace"],
            recommended_tools=["code_executor", "file_manager"],
            dependencies=[],
            requires_approval=True,
        ),
        Task(
            id="task-2",
            description="Run correctness tests on both implementations",
            required_inputs=["fibonacci.py"],
            expected_outputs=["test results"],
            recommended_tools=["code_executor"],
            dependencies=["task-1"],
            requires_approval=True,
        ),
        Task(
            id="task-3",
            description="Generate Markdown documentation report",
            required_inputs=["fibonacci.py", "test results"],
            expected_outputs=["fibonacci_docs.md in output/"],
            recommended_tools=["document_generator"],
            dependencies=["task-1", "task-2"],
            requires_approval=True,
        ),
        Task(
            id="task-4",
            description="Save project summary artifact",
            required_inputs=["all prior outputs"],
            expected_outputs=["project_summary.md in output/"],
            recommended_tools=["document_generator"],
            dependencies=["task-3"],
            requires_approval=False,
        ),
    ])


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


async def run_dry_simulation(job_description: str) -> None:
    """
    Drive the full job workflow without any API calls.

    - The Planner returns a pre-scripted plan.
    - The Orchestrator responses are scripted text.
    - code_executor, file_manager, and document_generator run for real.
    - HITL gates are shown explicitly, then auto-approved.
    - A rollback demonstration is included.
    """
    sys.path.insert(0, ".")
    from main import create_new_job
    from models.job import JobStatus, WorkflowPhase
    from models.plan import TaskStatus
    from models.hitl import HitlGate

    console.print(
        Panel(
            "[bold]Coworker3 — Workflow Simulation[/bold]  [dim](DRY RUN)[/dim]\n"
            "[dim]No API calls. Scripted plan + scripted LLM responses.\n"
            "Code executor, file manager, and document generator run for real.[/dim]",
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
    section("2 · Plan Generation  [Planner Agent]")
    agent_says("Planner",
        "I've decomposed your job into 4 tasks. Here is the structured plan:"
    )

    plan = _make_scripted_plan()
    ctx.job_state.plan = plan
    ctx.job_state.transition_to(WorkflowPhase.PLANNING)
    ctx.job_state.transition_to(WorkflowPhase.AWAITING_PLAN_APPROVAL)
    ctx.save()

    show_plan(plan)

    agent_says("Orchestrator",
        "The Planner has generated a 4-task plan. "
        "Each task that writes code or files requires your approval before execution. "
        "Task 4 (save summary) is marked as safe and will run without a gate.\n\n"
        "**Do you approve this plan?**"
    )

    # ── Stage 3: Plan approval ────────────────────────────────────────────────
    section("3 · Plan Approval  [simulated user]")
    user_says("/approve  — Looks good, proceed!")

    ctx.job_state.transition_to(WorkflowPhase.EXECUTING)
    ctx.job_state.status = JobStatus.IN_PROGRESS
    ctx.save()

    agent_says("Orchestrator",
        "Plan approved. Starting execution. I will request your approval before "
        "each significant step."
    )

    # ── Stage 4: Execute tasks ─────────────────────────────────────────────────
    section("4 · Task Execution  [Orchestrator + Tools]")

    # ----- task-1 -----
    task1 = plan.get_task("task-1")
    task1.status = TaskStatus.IN_PROGRESS

    console.print("[bold blue]Orchestrator:[/bold blue]")
    console.print(Markdown(
        "**Starting task-1**: Implement the Fibonacci module.\n\n"
        "I am about to write and execute Python code that defines both a "
        "recursive and a memoised Fibonacci function."
    ))
    console.print()

    # HITL gate
    gate1 = HitlGate(task_id="task-1",
                     task_description=task1.description,
                     proposed_action="Execute Python code to implement fibonacci.py")
    ctx.pending_gate = gate1
    ctx.job_state.awaiting_hitl_approval = True
    ctx.job_state.pending_gate_id = gate1.gate_id
    ctx.save()

    console.print(Panel(
        f"[bold yellow]APPROVAL REQUIRED[/bold yellow]  (gate {gate1.gate_id})\n"
        f"Task:   {gate1.task_description}\n"
        f"Action: {gate1.proposed_action}\n\n"
        f"  /approve  — proceed\n"
        f"  /reject [comment]  — cancel",
        border_style="yellow",
    ))
    console.print()

    # Auto-approve
    console.print("[dim][SIMULATION] User types: /approve[/dim]")
    user_says("/approve")
    ctx.job_state.awaiting_hitl_approval = False
    ctx.job_state.pending_gate_id = None
    ctx.pending_gate = None
    ctx.job_state.record_decision("task-1", "approved", "auto-approved in dry-run")
    ctx.save()

    agent_says("Orchestrator", "Approved. Running code now...")

    # Real tool execution
    result1a = ctx.code_executor.run(_FIBONACCI_IMPL_CODE)
    show_tool_output("code_executor", _FIBONACCI_IMPL_CODE, result1a.output)

    result1b = ctx.file_manager.write("fibonacci.py", _FIBONACCI_IMPL_CODE)
    console.print(f"  [dim]>> Tool: file_manager.write  →  {result1b.output}[/dim]\n")

    ctx.job_state.artifacts["fibonacci.py"] = f"{ctx.config.workspace_dir}/fibonacci.py"
    task1.status = TaskStatus.COMPLETED
    task1.result = "Fibonacci module implemented and saved to workspace/fibonacci.py"
    ctx.job_state.completed_steps.append("task-1")
    ctx.save()

    agent_says("Orchestrator",
        "task-1 complete. `fibonacci.py` saved to workspace with both implementations.\n"
        "Output confirms first 12 values are correct."
    )

    # ----- task-2 -----
    task2 = plan.get_task("task-2")
    task2.status = TaskStatus.IN_PROGRESS

    # HITL gate
    gate2 = HitlGate(task_id="task-2",
                     task_description=task2.description,
                     proposed_action="Run 9 correctness test cases against both implementations")
    ctx.pending_gate = gate2
    ctx.job_state.awaiting_hitl_approval = True
    ctx.job_state.pending_gate_id = gate2.gate_id
    ctx.save()

    console.print(Panel(
        f"[bold yellow]APPROVAL REQUIRED[/bold yellow]  (gate {gate2.gate_id})\n"
        f"Task:   {gate2.task_description}\n"
        f"Action: {gate2.proposed_action}",
        border_style="yellow",
    ))
    console.print()

    console.print("[dim][SIMULATION] User types: /approve[/dim]")
    user_says("/approve")
    ctx.job_state.awaiting_hitl_approval = False
    ctx.job_state.pending_gate_id = None
    ctx.pending_gate = None
    ctx.job_state.record_decision("task-2", "approved", "auto-approved in dry-run")
    ctx.save()

    agent_says("Orchestrator", "Approved. Running tests...")

    result2 = ctx.code_executor.run(_TEST_CODE)
    show_tool_output("code_executor", _TEST_CODE, result2.output)

    task2.status = TaskStatus.COMPLETED
    task2.result = result2.output.strip().splitlines()[-1] if result2.output else "Tests complete"
    ctx.job_state.completed_steps.append("task-2")
    ctx.save()

    agent_says("Orchestrator",
        "task-2 complete. All 9 test cases passed for both `fibonacci_recursive` "
        "and `fibonacci_memoised`."
    )

    # ----- task-3 -----
    task3 = plan.get_task("task-3")
    task3.status = TaskStatus.IN_PROGRESS

    gate3 = HitlGate(task_id="task-3",
                     task_description=task3.description,
                     proposed_action="Generate fibonacci_docs.md in output/")
    ctx.pending_gate = gate3
    ctx.job_state.awaiting_hitl_approval = True
    ctx.job_state.pending_gate_id = gate3.gate_id
    ctx.save()

    console.print(Panel(
        f"[bold yellow]APPROVAL REQUIRED[/bold yellow]  (gate {gate3.gate_id})\n"
        f"Task:   {gate3.task_description}\n"
        f"Action: {gate3.proposed_action}",
        border_style="yellow",
    ))
    console.print()

    console.print("[dim][SIMULATION] User types: /approve[/dim]")
    user_says("/approve")
    ctx.job_state.awaiting_hitl_approval = False
    ctx.job_state.pending_gate_id = None
    ctx.pending_gate = None
    ctx.job_state.record_decision("task-3", "approved", "auto-approved in dry-run")
    ctx.save()

    agent_says("Orchestrator", "Approved. Generating documentation...")

    result3 = ctx.doc_generator.generate(
        title="Fibonacci Module — Documentation",
        content=_DOC_CONTENT,
        filename="fibonacci_docs.md",
        metadata={"job_id": ctx.job_state.job_id, "status": "generated in dry-run"},
    )
    console.print(f"  [dim]>> Tool: document_generator[/dim]")
    console.print(Panel(result3.output[:400], title="[dim]output[/dim]", border_style="dim"))
    console.print()

    ctx.job_state.artifacts["fibonacci_docs.md"] = f"{ctx.config.output_dir}/fibonacci_docs.md"
    task3.status = TaskStatus.COMPLETED
    task3.result = "Documentation saved to output/fibonacci_docs.md"
    ctx.job_state.completed_steps.append("task-3")
    ctx.save()

    agent_says("Orchestrator", "task-3 complete. Documentation saved to `output/fibonacci_docs.md`.")

    # ----- task-4 (no approval needed) -----
    task4 = plan.get_task("task-4")
    task4.status = TaskStatus.IN_PROGRESS

    agent_says("Orchestrator",
        "**Starting task-4**: Save project summary. "
        "This task is marked safe — no approval gate required."
    )

    summary_content = (
        f"## Job\n\n{job_description}\n\n"
        f"## Session\n\n`{ctx.job_state.job_id}`\n\n"
        f"## Tasks Completed\n\n"
        + "\n".join(f"- **{t.id}**: {t.description} — {t.result}" for t in plan.tasks[:3])
        + "\n\n## Artifacts\n\n"
        + "\n".join(f"- `{name}`: {path}" for name, path in ctx.job_state.artifacts.items())
    )

    result4 = ctx.doc_generator.generate(
        title="Project Summary",
        content=summary_content,
        filename="project_summary.md",
    )
    ctx.job_state.artifacts["project_summary.md"] = f"{ctx.config.output_dir}/project_summary.md"
    task4.status = TaskStatus.COMPLETED
    task4.result = "Project summary saved to output/project_summary.md"
    ctx.job_state.completed_steps.append("task-4")
    ctx.job_state.status = JobStatus.COMPLETED
    ctx.job_state.transition_to(WorkflowPhase.COMPLETED)
    ctx.save()

    agent_says("Orchestrator", "task-4 complete. Project summary saved.")

    # ── Stage 5: Completion ───────────────────────────────────────────────────
    section("5 · Job Complete")
    agent_says("Orchestrator",
        "All 4 tasks completed successfully. Here is what was accomplished:\n\n"
        "1. **fibonacci.py** — Python module with recursive and memoised implementations\n"
        "2. **Tests** — 9 test cases, all passed for both functions\n"
        "3. **fibonacci_docs.md** — Full Markdown documentation with usage examples\n"
        "4. **project_summary.md** — Project summary with session and artifact index\n\n"
        "The session is persisted and can be resumed at any time:\n"
        f"`python main.py --load {ctx.job_state.job_id}`"
    )

    # ── Stage 6: Rollback demo ────────────────────────────────────────────────
    section("6 · Rollback Demo  [state reversion]")
    agent_says("System",
        "Demonstrating workflow reversion: rolling back to task-2 "
        "(re-run tests with different parameters)."
    )
    user_says("/rollback task-2")

    ctx.job_state.rollback_to_task("task-2")
    ctx.save()

    console.print("[dim]State after rollback:[/dim]")
    rb_table = Table(show_lines=False)
    rb_table.add_column("Task", style="cyan")
    rb_table.add_column("Status after rollback")
    for t in plan.tasks:
        rb_table.add_row(t.id, t.status.value)
    console.print(rb_table)
    console.print()

    agent_says("Orchestrator",
        "Rolled back to task-2. Tasks 2, 3, and 4 have been reset to PENDING. "
        "Task-1 result is preserved.\n\n"
        "You can now modify inputs, re-run the tests with different parameters, "
        "or regenerate the documentation. Type `/approve` to re-execute task-2."
    )

    # ── Stage 7: Final state ──────────────────────────────────────────────────
    section("7 · Final Job State")
    show_job_state(ctx.job_state)

    console.print()
    console.print(f"[green]Session saved:[/green] sessions/{ctx.job_state.job_id}.json")
    console.print(f"[dim]Resume: python main.py --load {ctx.job_state.job_id}[/dim]")
    console.print()
    console.print("[dim]Workspace files:[/dim]")
    console.print(ctx.file_manager.list_files().output)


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
    from models.job import WorkflowPhase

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
            ctx.job_state.transition_to(WorkflowPhase.EXECUTING)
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Coworker3 workflow simulation")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run without any API calls (scripted plan + real tools)")
    parser.add_argument("--job", default=DEFAULT_JOB,
                        help="Job description to simulate")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.dry_run:
        asyncio.run(run_dry_simulation(args.job))
    else:
        asyncio.run(run_live_simulation(args.job))
