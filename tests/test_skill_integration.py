"""
End-to-end (no-API) integration test for the skills system.

Proves the full wiring: real seed skill on disk → SkillRegistry → CoworkerContext
activation → Option-B dynamic instructions carry the methodology into the prompt,
and the Planner prompt-composition receives the same body. No OpenAI calls.
"""

from __future__ import annotations

from config import Config
from context import CoworkerContext
from coworker_agents.orchestrator import _build_instructions
from coworker_agents.planner import PlannerAgent
from models.job import JobState
from skills.skill_registry import SkillRegistry


def _ctx_with_real_skills():
    cfg = Config()
    reg = SkillRegistry.from_directory("skills")
    return CoworkerContext(
        config=cfg,
        job_state=JobState(description="Relocate the Madrid office"),
        session_manager=None,
        retriever=None,
        code_executor=None,
        file_manager=None,
        doc_generator=None,
        skill_registry=reg,
    )


def test_office_relocation_skill_reaches_orchestrator_prompt():
    ctx = _ctx_with_real_skills()
    assert "plan_office_relocation" in ctx.skill_registry

    ctx.activate_skill("plan_office_relocation")

    class _Wrapper:
        context = ctx

    class _Agent:
        pass

    prompt = _build_instructions(_Wrapper(), _Agent())

    # Catalog visible (Option B), and the activated body carries the methodology.
    assert "AVAILABLE SKILLS" in prompt
    assert "ACTIVE SKILL PROCEDURES" in prompt
    assert "Phase 1 — Preparation" in prompt
    assert "Phase 6 — Closure" in prompt
    # The conditional logic from the docx must survive into the prompt.
    assert "ADVANCED" in prompt
    assert "NO_REMOTE" in prompt


def test_office_relocation_skill_reaches_planner_prompt():
    ctx = _ctx_with_real_skills()
    ctx.activate_skill("plan_office_relocation")

    planner = PlannerAgent.__new__(PlannerAgent)
    prompt = planner._compose_prompt(
        ctx.job_state.description,
        rag_context=None,
        skill_bodies=list(ctx.active_skills.values()),
    )
    assert "ACTIVE SKILL PROCEDURES" in prompt
    assert "Infrastructure Setup" in prompt
    assert "Relocate the Madrid office" in prompt


def test_trigger_match_suggests_relocation_skill():
    ctx = _ctx_with_real_skills()
    hits = ctx.skill_registry.find_by_trigger(
        "We need to relocate office to a new building next quarter"
    )
    assert any(s.name == "plan_office_relocation" for s in hits)
