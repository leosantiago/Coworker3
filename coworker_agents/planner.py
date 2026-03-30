"""
Planner Agent — decomposes a job description into a structured task plan.

This agent is called as a service (not via SDK handoff). It uses structured
output (output_type=Plan) so the result is always a validated Pydantic object.
"""

from __future__ import annotations

from agents import Agent, Runner

from models.plan import Plan
from utils.logger import get_logger

logger = get_logger(__name__)

_PLANNER_INSTRUCTIONS = """
You are an expert task planner. Given a job description, decompose it into a
clear, structured, actionable sequence of tasks.

RULES:
- Generate between 3 and 10 tasks for most jobs. Prefer fewer, well-defined tasks.
- Assign a short unique ID to each task: "task-1", "task-2", etc.
- Use dependencies to express ordering constraints, not just sequential numbering.
- recommended_tools must only reference values from this list:
    code_executor, file_manager, document_generator, expert_knowledge
- Set requires_approval=false only for simple, safe, reversible tasks (e.g. read-only).
- Set requires_approval=true for tasks that produce outputs, modify files, or run code.
- assigned_agent should be one of: CodeExecutorAgent, FileManagerAgent, DocumentAgent,
  ExpertAgent, or null if the Orchestrator should handle it directly.

OUTPUT:
Return a JSON object that matches the Plan schema exactly. Do not include any
explanatory text — only the JSON object.
""".strip()


class PlannerAgent:
    """
    Wraps the SDK Planner Agent with a clean Python interface.

    Usage:
        planner = PlannerAgent(model="gpt-4o")
        plan = await planner.generate_plan("Build a REST API for user management")
        plan = await planner.refine_plan(plan, "Add an email validation task")
    """

    def __init__(self, model: str = "gpt-4o") -> None:
        self._agent = Agent(
            name="Planner",
            instructions=_PLANNER_INSTRUCTIONS,
            output_type=Plan,
            model=model,
        )

    async def generate_plan(
        self, job_description: str, rag_context: str | None = None
    ) -> Plan:
        """
        Generate a task plan for the given job description.

        Args:
            job_description: Natural language description of the job to accomplish.
            rag_context:     Optional text retrieved from the knowledge base.
                             When provided it is prepended to the prompt so the
                             Planner can follow any stored instructions or constraints.

        Returns:
            A validated Plan object with all tasks populated.
        """
        logger.info("Generating plan for job: %s", job_description[:80])

        if rag_context:
            prompt = (
                f"Knowledge base context (use this to shape the plan):\n"
                f"{rag_context}\n\n"
                f"---\n\n"
                f"Job description:\n{job_description}"
            )
            logger.info("Planner received %d chars of RAG context", len(rag_context))
        else:
            prompt = f"Job description:\n{job_description}"

        result = await Runner.run(self._agent, prompt)
        plan: Plan = result.final_output
        logger.info("Plan generated with %d tasks", len(plan.tasks))
        return plan

    async def refine_plan(self, current_plan: Plan, feedback: str) -> Plan:
        """
        Revise an existing plan based on user feedback.

        Args:
            current_plan: The plan to revise.
            feedback:     User instructions describing the desired changes.

        Returns:
            A new validated Plan object incorporating the feedback.
        """
        logger.info("Refining plan based on feedback: %s", feedback[:80])
        plan_json = current_plan.model_dump_json(indent=2)
        prompt = (
            f"Current plan:\n{plan_json}\n\n"
            f"User feedback:\n{feedback}\n\n"
            f"Produce a revised plan that addresses the feedback."
        )
        result = await Runner.run(self._agent, prompt)
        revised: Plan = result.final_output
        logger.info("Revised plan has %d tasks", len(revised.tasks))
        return revised
