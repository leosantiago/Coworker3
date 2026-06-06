"""
Coworker3 — Multi-agent AI Coworker
Entry point and interactive CLI.

Usage:
    python main.py                        # Start a new job
    python main.py --list                 # List saved sessions
    python main.py --load <job_id>        # Resume an existing session
    python main.py --load-kb <path>       # Load a file or directory into this job's knowledge base
    python main.py --load-kb-global <path># Load into the shared KB (visible to every job)
    python main.py --list-kb [job_id]     # List documents in a job's knowledge base (or all)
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
from skills.skill_registry import SkillRegistry
from storage.session_manager import SessionManager
from tools.code_executor import CodeExecutorTool
from tools.document_generator import DocumentGeneratorTool
from tools.file_manager import FileManagerTool
from utils.document_reader import iter_supported_files, read_document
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
    shared_store = ChromaVectorStore(
        collection_name=config.chroma_collection_prefix + config.chroma_shared_collection,
        persist_directory=config.chroma_persist_dir,
    )
    retriever = Retriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        chunk_size=config.rag_chunk_size,
        chunk_overlap=config.rag_chunk_overlap,
        shared_store=shared_store,
    )

    # Tool implementations
    code_executor = CodeExecutorTool(
        timeout=config.code_execution_timeout,
        max_output_chars=config.max_tool_output_chars,
    )
    file_manager = FileManagerTool(workspace_dir=config.workspace_dir)
    doc_generator = DocumentGeneratorTool(output_dir=config.output_dir)

    # Skills — registry of procedural knowledge (descriptions injected into the
    # Orchestrator prompt; bodies loaded on demand). Empty when skills_dir is absent.
    skill_registry = (
        SkillRegistry.from_directory(config.skills_dir)
        if config.skills_enabled
        else SkillRegistry([])
    )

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
        skill_registry=skill_registry,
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


def list_kb_table(job_id: str | None) -> None:
    """
    Print the sources stored in a job's knowledge base.

    If *job_id* is None, every collection under the configured Chroma directory
    is listed. Pass a job_id to inspect a single collection.
    """
    import chromadb

    client = chromadb.PersistentClient(path=config.chroma_persist_dir)

    if job_id:
        target = config.chroma_collection_prefix + job_id
        existing = {getattr(c, "name", c) for c in client.list_collections()}
        if target not in existing:
            console.print(f"[red]No knowledge base found for job {job_id!r}.[/red]")
            return
        collection_names = [target]
    else:
        collection_names = sorted(
            getattr(c, "name", c) for c in client.list_collections()
        )
        if not collection_names:
            console.print("[dim]No knowledge bases found.[/dim]")
            return

    for name in collection_names:
        store = ChromaVectorStore(
            collection_name=name,
            persist_directory=config.chroma_persist_dir,
        )
        sources = store.list_sources()
        title = f"KB: {name} ({store.count()} chunks)"
        if not sources:
            console.print(f"[dim]{title} — empty[/dim]")
            continue
        table = Table(title=title, show_lines=False)
        table.add_column("Source", style="cyan")
        table.add_column("Chunks", justify="right", style="green")
        for source, chunks in sorted(sources.items()):
            table.add_row(source, str(chunks))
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

    elif cmd == "/skills":
        registry = ctx.skill_registry
        if registry is None or len(registry) == 0:
            console.print("[dim]No skills available.[/dim]")
            return True, None
        table = Table(title="Skills", show_lines=False)
        table.add_column("Name", style="cyan")
        table.add_column("Active", justify="center", style="green")
        table.add_column("Phase", style="magenta")
        table.add_column("Description")
        for meta in registry.list_descriptions():
            active = "●" if meta["name"] in ctx.active_skills else ""
            table.add_row(
                meta["name"],
                active,
                meta["phase_hint"] or "-",
                meta["description"],
            )
        console.print(table)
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
            "| /skills            | List available skills and which are active |\n"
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
# Knowledge base ingestion
# ─────────────────────────────────────────────────────────────────────────────


def ingest_kb_file(path: Path, retriever: Retriever) -> int:
    """Ingest a single document into the given retriever. Returns chunks added."""
    try:
        text, fmt = read_document(path)
    except FileNotFoundError:
        console.print(f"[red]File not found: {path}[/red]")
        return 0
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return 0
    except ImportError as exc:
        console.print(f"[red]{exc}[/red]")
        return 0

    if not text.strip():
        console.print(f"[yellow]Skipped (empty): {path.name}[/yellow]")
        return 0

    count = retriever.ingest(text, source=path.name)
    console.print(
        f"[green]Loaded {count} chunks from {path.name} ({fmt}).[/green]"
    )
    return count


def ingest_kb_directory(directory: Path, retriever: Retriever) -> None:
    """Recursively ingest every supported file under *directory*."""
    files = list(iter_supported_files(directory, recursive=True))
    if not files:
        console.print(
            f"[yellow]No supported files found under {directory}.[/yellow]"
        )
        return

    console.print(
        f"[cyan]Ingesting {len(files)} file(s) from {directory}...[/cyan]"
    )
    total_chunks = 0
    failed = 0
    for path in files:
        try:
            total_chunks += ingest_kb_file(path, retriever)
        except Exception as exc:  # ingestion of one file shouldn't kill the batch
            console.print(f"[red]Failed to ingest {path.name}: {exc}[/red]")
            failed += 1

    summary = (
        f"[bold green]Done. {len(files) - failed}/{len(files)} files, "
        f"{total_chunks} chunks total.[/bold green]"
    )
    if failed:
        summary += f" [red]{failed} failed.[/red]"
    console.print(summary)


def ingest_kb_path(path: Path, retriever: Retriever) -> None:
    """Dispatch ingestion: directory → recursive batch; file → single ingest."""
    if not path.exists():
        console.print(f"[red]Knowledge path not found: {path}[/red]")
        return
    if path.is_dir():
        ingest_kb_directory(path, retriever)
    else:
        ingest_kb_file(path, retriever)


def list_skills_table() -> None:
    """Print a rich table of all skills discovered under the configured skills_dir."""
    registry = SkillRegistry.from_directory(config.skills_dir)
    if len(registry) == 0:
        console.print(f"[dim]No skills found under {config.skills_dir}/[/dim]")
        return
    table = Table(title=f"Skills ({config.skills_dir}/)", show_lines=True)
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Phase", style="magenta")
    table.add_column("Triggers")
    table.add_column("Description")
    for meta in registry.list_descriptions():
        table.add_row(
            meta["name"],
            meta["phase_hint"] or "-",
            ", ".join(meta["triggers"]) or "-",
            meta["description"],
        )
    console.print(table)


def build_shared_retriever() -> Retriever:
    """Build a Retriever whose primary store is the cross-job shared collection."""
    embedding_service = EmbeddingService(model=config.embedding_model)
    shared_store = ChromaVectorStore(
        collection_name=config.chroma_collection_prefix + config.chroma_shared_collection,
        persist_directory=config.chroma_persist_dir,
    )
    return Retriever(
        embedding_service=embedding_service,
        vector_store=shared_store,
        chunk_size=config.rag_chunk_size,
        chunk_overlap=config.rag_chunk_overlap,
    )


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
        metavar="PATH",
        help=(
            "Load a file or directory into the knowledge base at startup. "
            "Directories are scanned recursively for supported formats "
            "(.txt, .md, .rst, .pdf, .docx)."
        ),
    )
    parser.add_argument(
        "--load-kb-global",
        metavar="PATH",
        help=(
            "Ingest a file or directory into the SHARED knowledge base, which "
            "every job reads alongside its own per-job KB. Runs and exits — "
            "does not start or resume a job."
        ),
    )
    parser.add_argument(
        "--list-kb",
        nargs="?",
        const="",
        default=None,
        metavar="JOB_ID",
        help=(
            "List the documents stored in a job's knowledge base. "
            "With no JOB_ID, every collection is listed."
        ),
    )
    parser.add_argument(
        "--list-skills",
        action="store_true",
        help="List all available skills (procedural knowledge) and exit.",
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

    # --list-kb: show KB sources and exit
    if args.list_kb is not None:
        list_kb_table(args.list_kb or None)
        return

    # --list-skills: show available skills and exit
    if args.list_skills:
        list_skills_table()
        return

    # --load-kb-global: ingest into the shared KB and exit
    if args.load_kb_global:
        ingest_kb_path(Path(args.load_kb_global), build_shared_retriever())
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

    # Restore any skills that were active when the session was saved.
    if job_state.active_skill_names:
        ctx.rehydrate_skills()

    # --load-kb: ingest a knowledge file or directory into this job's KB
    if args.load_kb:
        ingest_kb_path(Path(args.load_kb), ctx.retriever)

    # Run the conversation loop
    await conversation_loop(ctx, orchestrator, initial_message=initial_message)


if __name__ == "__main__":
    asyncio.run(main())
