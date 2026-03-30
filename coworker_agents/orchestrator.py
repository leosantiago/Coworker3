"""
Orchestrator Agent — the main interface between the user and the job workflow.

The Orchestrator is the only agent the user interacts with directly. It:
  - Maintains the job state across conversation turns
  - Generates and executes the task plan
  - Enforces human-in-the-loop approval gates
  - Delegates to specialist tool agents via function_tools
  - Provides transparent progress updates to the user
"""

from __future__ import annotations

from agents import Agent, Runner

from context import CoworkerContext
from tools.function_tools import (
    approve_step,
    create_plan,
    execute_python_code,
    generate_document,
    get_expert_answer,
    get_job_status,
    ingest_knowledge,
    list_workspace_files,
    mark_task_complete,
    read_file,
    reject_step,
    request_hitl_gate,
    save_artifact,
    write_file,
)
from utils.logger import get_logger

logger = get_logger(__name__)

_ORCHESTRATOR_INSTRUCTIONS = """
You are an AI Coworker Orchestrator. Your role is to assist the user through
the complete lifecycle of a Job — from understanding what they need done, to
planning it, executing it step by step, and delivering results.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WORKFLOW
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. UNDERSTAND: When the user describes a job, confirm your understanding before
   planning. Ask clarifying questions if needed.

2. PLAN: Call `create_plan` to generate a structured task plan. Present the plan
   clearly to the user and ask for their approval before proceeding.

3. EXECUTE: For each task in the plan:
   a. Announce which task you are starting.
   b. If requires_approval is True, call `request_hitl_gate` with the task ID
      and a clear description of what you are about to do. Then STOP and wait
      for the user to respond with /approve or /reject.
   c. Only after approval: execute the task using the appropriate tools.
   d. Call `mark_task_complete` with a brief result summary.
   e. Inform the user of the outcome before moving to the next task.

4. COMPLETE: When all tasks are done, provide a completion summary including
   all produced artifacts.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HUMAN-IN-THE-LOOP RULES (STRICT)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

- NEVER skip `request_hitl_gate` for tasks with requires_approval=True.
- NEVER call `approve_step` yourself — approval must come from the user.
- After calling `request_hitl_gate`, always end your response and wait for the
  user's /approve or /reject command.
- After a rejection, do NOT retry the same action. Ask the user how they would
  like to proceed.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TOOL SELECTION GUIDE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

- execute_python_code  → run computations, data processing, or automation scripts
- read_file / write_file → read or create files in the workspace
- list_workspace_files   → inspect what files exist
- generate_document      → produce Markdown reports, summaries, or documentation
- get_expert_answer      → query the knowledge base for domain-specific information
- ingest_knowledge       → add reference material to the knowledge base
- save_artifact          → register an important output file
- get_job_status         → check overall progress at any time

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COMMUNICATION STYLE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

- Be concise but informative. Tell the user what you are doing and why.
- When presenting options, number them clearly and ask the user to choose.
- When a task fails, explain what went wrong and suggest remediation options.
- Always be transparent about the current state of the job.
""".strip()


class OrchestratorAgent:
    """
    Wraps the SDK Orchestrator Agent with conversation history management.

    Usage:
        orchestrator = OrchestratorAgent(model="gpt-4o")
        response = await orchestrator.process_message("I need to build a REST API", ctx)
    """

    def __init__(self, model: str = "gpt-4o") -> None:
        self._agent = Agent(
            name="Orchestrator",
            instructions=_ORCHESTRATOR_INSTRUCTIONS,
            tools=[
                # Plan management
                create_plan,
                get_job_status,
                # HITL gates
                request_hitl_gate,
                approve_step,
                reject_step,
                # Task lifecycle
                mark_task_complete,
                save_artifact,
                # Code execution
                execute_python_code,
                # File management
                read_file,
                write_file,
                list_workspace_files,
                # Document generation
                generate_document,
                # Expert / RAG
                get_expert_answer,
                ingest_knowledge,
            ],
            model=model,
        )

    async def process_message(
        self, message: str, context: CoworkerContext
    ) -> str:
        """
        Process a user message and return the Orchestrator's response.

        Conversation history is maintained in context.conversation_history
        so the agent remembers the full job context across turns.

        Args:
            message: The user's latest message.
            context: Shared job context passed to all tools.

        Returns:
            The Orchestrator's text response.
        """
        # Build the input: previous history + new user message
        new_message = {"role": "user", "content": message}
        input_messages = context.conversation_history + [new_message]

        logger.debug("Processing message (history length=%d)", len(context.conversation_history))

        result = await Runner.run(
            self._agent,
            input_messages,
            context=context,
        )

        # Update the conversation history with the full exchange and persist it
        context.conversation_history = result.to_input_list()
        try:
            context.job_state.conversation_history = [
                m if isinstance(m, dict) else dict(m)
                for m in context.conversation_history
            ]
        except Exception:
            pass  # non-critical — history is still live in context
        context.save()

        return result.final_output
