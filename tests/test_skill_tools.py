"""Tests for the skill function-tools and Option-B dynamic prompt injection."""

from __future__ import annotations

import pytest

from config import Config
from context import CoworkerContext
from models.job import JobState
from skills.skill_registry import Skill, SkillRegistry
from tools.function_tools import list_skills, load_skill, unload_skill

from tests.conftest import call_tool


def _real_ctx(max_active_skills=3, with_skills=True):
    """A real CoworkerContext (not a MagicMock) so skill helpers run for real."""
    cfg = Config(max_active_skills=max_active_skills)
    reg = SkillRegistry(
        [
            Skill(name="reloc", description="Office relocation methodology.",
                  triggers=["office move"], phase_hint="Planning",
                  _body_cache="RELOCATION PROCEDURE BODY"),
            Skill(name="sb", description="Service bulletin methodology.",
                  triggers=["service bulletin"], _body_cache="SB PROCEDURE BODY"),
        ]
    ) if with_skills else SkillRegistry([])

    class _Wrapper:
        pass

    ctx = CoworkerContext(
        config=cfg,
        job_state=JobState(description="test"),
        session_manager=_NoopSaver(),
        retriever=None,
        code_executor=None,
        file_manager=None,
        doc_generator=None,
        skill_registry=reg,
    )
    w = _Wrapper()
    w.context = ctx
    return w, ctx


class _NoopSaver:
    def save(self, *a, **k):
        pass


# ─────────────────────────────────────────────────────────────────────────────
# list_skills
# ─────────────────────────────────────────────────────────────────────────────


async def test_list_skills_shows_catalog():
    w, _ = _real_ctx()
    out = await call_tool(list_skills, w)
    assert "reloc" in out and "sb" in out
    assert "Office relocation methodology." in out


async def test_list_skills_marks_active():
    w, ctx = _real_ctx()
    ctx.activate_skill("reloc")
    out = await call_tool(list_skills, w)
    assert "[ACTIVE]" in out


async def test_list_skills_none_available():
    w, _ = _real_ctx(with_skills=False)
    out = await call_tool(list_skills, w)
    assert out == "No skills are available."


# ─────────────────────────────────────────────────────────────────────────────
# load_skill / unload_skill
# ─────────────────────────────────────────────────────────────────────────────


async def test_load_skill_activates_and_returns_body():
    w, ctx = _real_ctx()
    out = await call_tool(load_skill, w, skill_name="reloc")
    assert "RELOCATION PROCEDURE BODY" in out
    assert "reloc" in ctx.active_skills
    assert ctx.job_state.active_skill_names == ["reloc"]


async def test_load_unknown_skill_returns_error():
    w, _ = _real_ctx()
    out = await call_tool(load_skill, w, skill_name="ghost")
    assert "Could not load skill" in out
    assert "Unknown skill" in out


async def test_load_skill_cap_message():
    w, ctx = _real_ctx(max_active_skills=1)
    await call_tool(load_skill, w, skill_name="reloc")
    out = await call_tool(load_skill, w, skill_name="sb")
    assert "max of 1 active" in out


async def test_unload_skill():
    w, ctx = _real_ctx()
    await call_tool(load_skill, w, skill_name="reloc")
    out = await call_tool(unload_skill, w, skill_name="reloc")
    assert "unloaded" in out
    assert "reloc" not in ctx.active_skills


async def test_unload_not_active():
    w, _ = _real_ctx()
    out = await call_tool(unload_skill, w, skill_name="reloc")
    assert "was not active" in out


# ─────────────────────────────────────────────────────────────────────────────
# Option-B dynamic instructions
# ─────────────────────────────────────────────────────────────────────────────


def test_build_instructions_injects_catalog_and_active_bodies():
    from coworker_agents.orchestrator import _build_instructions

    w, ctx = _real_ctx()
    ctx.activate_skill("reloc")

    class _Agent:
        pass

    prompt = _build_instructions(w, _Agent())
    # Catalog (descriptions) always present
    assert "AVAILABLE SKILLS" in prompt
    assert "Office relocation methodology." in prompt
    # Active body present only for the loaded skill
    assert "ACTIVE SKILL PROCEDURES" in prompt
    assert "RELOCATION PROCEDURE BODY" in prompt
    assert "SB PROCEDURE BODY" not in prompt


def test_build_instructions_no_skills_is_just_base():
    from coworker_agents.orchestrator import _build_instructions, _ORCHESTRATOR_INSTRUCTIONS

    w, _ = _real_ctx(with_skills=False)

    class _Agent:
        pass

    prompt = _build_instructions(w, _Agent())
    assert prompt == _ORCHESTRATOR_INSTRUCTIONS
