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
    advance_phase,
    approve_step,
    create_plan,
    execute_python_code,
    generate_document,
    get_expert_answer,
    get_job_status,
    get_phase_status,
    ingest_knowledge,
    list_workspace_files,
    mark_task_complete,
    read_file,
    reject_step,
    request_manual_task_output,
    revise_plan,
    save_artifact,
    submit_manual_output,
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

2. PLAN: Call `create_plan` to generate a structured task plan. The plan will
   include job-specific domain phases (e.g. "Discovery → Analysis → Delivery").
   Present both the phases and the tasks clearly to the user. Ask for approval
   before proceeding. The user may respond with /approve to continue or /reject
   [comment] to request changes — loop as needed:
     a. If approved: call `approve_step` and begin execution.
     b. If rejected: call `reject_step`, then immediately call `revise_plan`
        with the user's comment as feedback. Present the revised plan and ask
        for approval again. Repeat until the user approves.

3. EXECUTE: For each task in the plan:
   a. Announce which task you are starting, including its domain phase.
   b. If the task CANNOT be completed with the available tools, call
      `request_manual_task_output` and present the expected outputs to the user.
      STOP and wait for their response. Once they provide the outputs, call
      `submit_manual_output` with their full response. If validation warns of
      missing items, ask the user to complete their answer before resubmitting.
      Only after `submit_manual_output` succeeds call `mark_task_complete`.
   c. Otherwise: execute the task using the appropriate tools, then call
      `mark_task_complete` with the result summary.
   d. If requires_approval is True, `mark_task_complete` will automatically open
      a post-execution review gate. Present the result to the user and STOP —
      wait for them to respond with /approve or /reject [comment].
      - /approve: call `approve_step` to finalise the task and continue.
      - /reject:  call `reject_step`, then re-execute the task addressing the
        user's feedback, and call `mark_task_complete` again.
   e. Inform the user of the outcome before moving to the next task.
   f. When all tasks in the current domain phase are done, call `advance_phase`
      and announce the phase transition to the user before continuing.

4. COMPLETE: When all tasks are done, provide a completion summary including
   all produced artifacts and the phases that were traversed.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HUMAN-IN-THE-LOOP RULES (STRICT)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

- NEVER call `approve_step` yourself — approval must come from the user.
- When `mark_task_complete` returns a REVIEW REQUIRED message, present the
  result to the user and always end your response there. Wait for /approve
  or /reject before doing anything else.
- After a rejection, address the user's feedback before re-executing the task.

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
- revise_plan                 → revise the current plan based on user feedback; re-opens plan approval
- advance_phase               → move to the next domain phase when all phase tasks are done
- get_phase_status            → show current domain phase progress summary
- request_manual_task_output  → pause and ask the user to supply outputs for a non-automatable task
- submit_manual_output        → validate and store the user's manual output, then unblock execution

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
                revise_plan,
                get_job_status,
                # HITL gates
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
                # Domain phase management
                advance_phase,
                get_phase_status,
                # Manual task output (non-automatable tasks)
                request_manual_task_output,
                submit_manual_output,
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
