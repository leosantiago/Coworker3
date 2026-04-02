"""
Coworker3 — Multi-agent AI Coworker
Entry point and interactive CLI.

Usage:
    python main.py                        # Start a new job
    python main.py --list                 # List saved sessions
    python main.py --load <job_id>        # Resume an existing session
    python main.py --load-kb <file>       # Load a text file into the knowledge base
    python main.py --debug                # Enable verbose logging
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from coworker_agents.expert import ExpertAgent
from coworker_agents.orchestrator import OrchestratorAgent
from coworker_agents.planner import PlannerAgent
from config import config
from context import CoworkerContext
from models.job import JobState, WorkflowPhase
from rag.embeddings import EmbeddingService
from rag.retriever import Retriever
from rag.vector_store import ChromaVectorStore
from storage.session_manager import SessionManager
from tools.code_executor import CodeExecutorTool
from tools.document_generator import DocumentGeneratorTool
from tools.file_manager import FileManagerTool
from utils.document_reader import read_document
from utils.logger import setup_logging

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# System assembly
# ─────────────────────────────────────────────────────────────────────────────


def build_system(job_state: JobState) -> CoworkerContext:
    """
    Wire all dependencies together and return a fully initialised CoworkerContext.

    This is the composition root — the only place where concrete classes are
    instantiated. Everything else receives its dependencies via CoworkerContext.
    """
    session_manager = SessionManager(config.sessions_dir)

    # RAG stack — each job has its own isolated ChromaDB collection
    collection_name = job_state.chroma_collection_name or (
        config.chroma_collection_prefix + job_state.job_id
    )
    job_state.chroma_collection_name = collection_name

    embedding_service = EmbeddingService(model=config.embedding_model)
    vector_store = ChromaVectorStore(
        collection_name=collection_name,
        persist_directory=config.chroma_persist_dir,
    )
    retriever = Retriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        chunk_size=config.rag_chunk_size,
        chunk_overlap=config.rag_chunk_overlap,
    )

    # Tool implementations
    code_executor = CodeExecutorTool(
        timeout=config.code_execution_timeout,
        max_output_chars=config.max_tool_output_chars,
    )
    file_manager = FileManagerTool(workspace_dir=config.workspace_dir)
    doc_generator = DocumentGeneratorTool(output_dir=config.output_dir)

    # Agents
    planner = PlannerAgent(model=config.model)
    expert = ExpertAgent(retriever=retriever, model=config.model)
    orchestrator = OrchestratorAgent(model=config.model)

    # Context — the single shared-state object
    ctx = CoworkerContext(
        config=config,
        job_state=job_state,
        session_manager=session_manager,
        retriever=retriever,
        code_executor=code_executor,
        file_manager=file_manager,
        doc_generator=doc_generator,
        planner=planner,
        expert=expert,
    )

    return ctx, orchestrator


# ─────────────────────────────────────────────────────────────────────────────
# Session helpers
# ─────────────────────────────────────────────────────────────────────────────


def create_new_job(description: str) -> JobState:
    """Create a fresh job state from a description."""
    return JobState(description=description)


def list_sessions_table() -> None:
    """Print a rich table of all saved sessions."""
    manager = SessionManager(config.sessions_dir)
    sessions = manager.list_sessions()

    if not sessions:
        console.print("[dim]No saved sessions found.[/dim]")
        return

    table = Table(title="Saved Sessions", show_lines=True)
    table.add_column("Job ID", style="cyan", no_wrap=True)
    table.add_column("Description")
    table.add_column("Status", style="green")
    table.add_column("Updated")

    for s in sessions:
        table.add_row(
            s["job_id"],
            s["description"],
            s["status"],
            s["updated_at"][:16],
        )
    console.print(table)


# ─────────────────────────────────────────────────────────────────────────────
# Slash command processing
# ─────────────────────────────────────────────────────────────────────────────


async def handle_slash_command(
    command: str, ctx: CoworkerContext, orchestrator: OrchestratorAgent
) -> tuple[bool, str | None]:
    """
    Process a slash command typed by the user.

    Returns (handled, message_to_forward):
        - handled=True if the command was consumed here.
        - message_to_forward is a synthetic message to send to the Orchestrator,
          or None if no follow-up is needed.
    """
    parts = command.strip().split(None, 1)
    cmd = parts[0].lower()
    args = parts[1] if len(parts) > 1 else ""

    if cmd == "/quit" or cmd == "/exit":
        console.print("[yellow]Saving session and exiting...[/yellow]")
        ctx.save()
        sys.exit(0)

    elif cmd == "/status":
        response = await orchestrator.process_message(
            "Please give me a status update on the current job.", ctx
        )
        console.print(Markdown(response))
        return True, None

    elif cmd == "/approve":
        if not ctx.job_state.awaiting_hitl_approval:
            console.print("[yellow]No approval gate is currently open.[/yellow]")
            return True, None
        gate_id = ctx.job_state.pending_gate_id or ""
        comment = args or ""
        # Forward approval signal to the Orchestrator so it can call approve_step
        return True, f"/approve gate_id={gate_id} comment={comment!r}"

    elif cmd == "/reject":
        if not ctx.job_state.awaiting_hitl_approval:
            console.print("[yellow]No approval gate is currently open.[/yellow]")
            return True, None
        gate_id = ctx.job_state.pending_gate_id or ""
        return True, f"/reject gate_id={gate_id} comment={args!r}"

    elif cmd == "/rollback":
        if not args:
            console.print("[yellow]Usage: /rollback <task_id>[/yellow]")
            return True, None
        task_id = args.strip()
        try:
            ctx.checkpoint(f"before_rollback_{task_id}")
            ctx.job_state.rollback_to_task(task_id)
            ctx.save()
            console.print(f"[green]Rolled back to task {task_id!r}.[/green]")
        except ValueError as exc:
            console.print(f"[red]Rollback failed: {exc}[/red]")
        return True, None

    elif cmd == "/artifacts":
        if not ctx.job_state.artifacts:
            console.print("[dim]No artifacts produced yet.[/dim]")
        else:
            table = Table(title="Job Artifacts")
            table.add_column("Name", style="cyan")
            table.add_column("Path")
            for name, path in ctx.job_state.artifacts.items():
                table.add_row(name, path)
            console.print(table)
        return True, None

    elif cmd == "/save":
        ctx.save()
        console.print(f"[green]Session saved (job_id: {ctx.job_state.job_id}).[/green]")
        return True, None

    elif cmd == "/plan":
        if ctx.job_state.plan is None:
            console.print("[dim]No plan generated yet.[/dim]")
        else:
            lines = []
            for task in ctx.job_state.plan.tasks:
                marker = {
                    "completed": "✓", "in_progress": "→",
                    "skipped": "↷", "failed": "✗"
                }.get(task.status.value, "○")
                lines.append(f"{marker} **[{task.id}]** {task.description}")
            console.print(Markdown("\n".join(lines)))
        return True, None

    elif cmd == "/help":
        help_text = (
            "**Available Commands**\n\n"
            "| Command | Description |\n"
            "|---------|-------------|\n"
            "| /approve [comment] | Approve the current plan or task |\n"
            "| /reject [comment]  | Reject — triggers plan revision loop if at plan stage |\n"
            "| /rollback <task_id>| Roll back to a previous task |\n"
            "| /plan              | Show the current task plan |\n"
            "| /status            | Get a job status update |\n"
            "| /artifacts         | List produced artifacts |\n"
            "| /save              | Save the session to disk |\n"
            "| /quit              | Save and exit |\n"
        )
        console.print(Markdown(help_text))
        return True, None

    return False, None


# ─────────────────────────────────────────────────────────────────────────────
# Main conversation loop
# ─────────────────────────────────────────────────────────────────────────────


async def conversation_loop(
    ctx: CoworkerContext,
    orchestrator: OrchestratorAgent,
    initial_message: str | None = None,
) -> None:
    """Run the interactive conversation loop."""
    console.print(
        Panel(
            f"[bold cyan]AI Coworker[/bold cyan] — Job: [italic]{ctx.job_state.description[:60]}[/italic]\n"
            f"[dim]Session ID: {ctx.job_state.job_id} | Type /help for commands[/dim]",
            expand=False,
        )
    )

    # If we have an initial message (e.g. from --load-kb or new job), send it first
    if initial_message:
        with console.status("[dim]Thinking...[/dim]"):
            response = await orchestrator.process_message(initial_message, ctx)
        console.print(Markdown(response))
        console.print()

    while True:
        try:
            user_input = console.input("[bold green]You:[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Interrupted. Type /quit to exit properly.[/yellow]")
            continue

        if not user_input:
            continue

        # Handle slash commands
        if user_input.startswith("/"):
            handled, forwarded = await handle_slash_command(user_input, ctx, orchestrator)
            if handled:
                if forwarded:
                    # Forward synthetic message to Orchestrator
                    with console.status("[dim]Thinking...[/dim]"):
                        response = await orchestrator.process_message(forwarded, ctx)
                    console.print(Markdown(response))
                continue

        # Regular message → send to Orchestrator
        with console.status("[dim]Thinking...[/dim]"):
            try:
                response = await orchestrator.process_message(user_input, ctx)
            except Exception as exc:
                console.print(f"[red]Error: {exc}[/red]")
                continue

        console.print()
        console.print("[bold blue]Assistant:[/bold blue]")
        console.print(Markdown(response))
        console.print()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Coworker3 — Multi-agent AI Coworker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--list", action="store_true", help="List saved sessions and exit.")
    parser.add_argument("--load", metavar="JOB_ID", help="Resume an existing session.")
    parser.add_argument(
        "--load-kb",
        metavar="FILE",
        help="Load a text file into the knowledge base at startup.",
    )
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug logging.")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()

    # Configure logging
    log_level = "DEBUG" if args.debug else "WARNING"
    setup_logging(level=log_level)

    # Expose API key to OpenAI SDK (which reads from the environment, not pydantic-settings)
    if config.openai_api_key:
        os.environ["OPENAI_API_KEY"] = config.openai_api_key

    # Validate API key
    if not config.openai_api_key:
        console.print(
            "[red]Error: OPENAI_API_KEY is not set. "
            "Copy .env.example to .env and add your key.[/red]"
        )
        sys.exit(1)

    # --list: show sessions and exit
    if args.list:
        list_sessions_table()
        return

    session_manager = SessionManager(config.sessions_dir)
    initial_message: str | None = None

    # --load: resume existing session
    if args.load:
        job_state = session_manager.load(args.load)
        if job_state is None:
            console.print(f"[red]Session {args.load!r} not found.[/red]")
            sys.exit(1)
        console.print(f"[green]Resuming session {args.load}...[/green]")
        initial_message = "I'm resuming our session. Please give me a brief status update."

    else:
        # New job — prompt for description
        console.print(Panel("[bold]Welcome to AI Coworker[/bold]", expand=False))
        console.print("Describe the job you want to accomplish:")
        try:
            description = console.input("[bold green]Job:[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Goodbye.[/yellow]")
            return

        if not description:
            console.print("[red]No job description provided. Exiting.[/red]")
            return

        job_state = create_new_job(description)
        session_manager.save(job_state)
        initial_message = f"My job is: {description}"

    # Build the system
    ctx, orchestrator = build_system(job_state)

    # Bug fix: restore conversation history into context on resume so the
    # Orchestrator has full memory of the prior conversation.
    if job_state.conversation_history:
        ctx.conversation_history = job_state.conversation_history

    # --load-kb: ingest a knowledge file (txt, md, pdf, docx, ...)
    if args.load_kb:
        kb_path = Path(args.load_kb)
        try:
            text, fmt = read_document(kb_path)
            if not text.strip():
                console.print(f"[yellow]Warning: {kb_path.name} appears to be empty.[/yellow]")
            else:
                count = ctx.expert.ingest_knowledge(text, source=kb_path.name)
                console.print(
                    f"[green]Loaded {count} chunks from {kb_path.name} "
                    f"({fmt}) into knowledge base.[/green]"
                )
        except FileNotFoundError:
            console.print(f"[red]Knowledge file not found: {args.load_kb}[/red]")
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
        except ImportError as exc:
            console.print(f"[red]{exc}[/red]")

    # Run the conversation loop
    await conversation_loop(ctx, orchestrator, initial_message=initial_message)


if __name__ == "__main__":
    asyncio.run(main())
