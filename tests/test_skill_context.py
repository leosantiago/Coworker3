"""Tests for skill activation/deactivation/rehydration on CoworkerContext."""

from __future__ import annotations

import pytest

from config import Config
from context import CoworkerContext
from models.job import JobState
from skills.skill_registry import Skill, SkillRegistry


def _ctx(max_active_skills=3):
    cfg = Config(max_active_skills=max_active_skills)
    reg = SkillRegistry(
        [
            Skill(name="a", description="Skill A", _body_cache="BODY-A"),
            Skill(name="b", description="Skill B", _body_cache="BODY-B"),
            Skill(name="c", description="Skill C", _body_cache="BODY-C"),
            Skill(name="d", description="Skill D", _body_cache="BODY-D"),
        ]
    )
    # Minimal context — only the fields the skill helpers touch are populated.
    return CoworkerContext(
        config=cfg,
        job_state=JobState(description="test"),
        session_manager=None,
        retriever=None,
        code_executor=None,
        file_manager=None,
        doc_generator=None,
        skill_registry=reg,
    )


def test_activate_skill_loads_body_and_records_name():
    ctx = _ctx()
    body = ctx.activate_skill("a")
    assert body == "BODY-A"
    assert ctx.active_skills == {"a": "BODY-A"}
    assert ctx.job_state.active_skill_names == ["a"]


def test_activate_unknown_skill_raises():
    ctx = _ctx()
    with pytest.raises(ValueError, match="Unknown skill"):
        ctx.activate_skill("nope")


def test_activate_is_idempotent():
    ctx = _ctx()
    ctx.activate_skill("a")
    ctx.activate_skill("a")
    assert ctx.job_state.active_skill_names == ["a"]
    assert len(ctx.active_skills) == 1


def test_active_skill_cap_enforced():
    ctx = _ctx(max_active_skills=2)
    ctx.activate_skill("a")
    ctx.activate_skill("b")
    with pytest.raises(ValueError, match="max of 2 active"):
        ctx.activate_skill("c")


def test_reactivating_existing_skill_at_cap_is_allowed():
    ctx = _ctx(max_active_skills=2)
    ctx.activate_skill("a")
    ctx.activate_skill("b")
    # Re-activating an already-active skill must not trip the cap.
    assert ctx.activate_skill("a") == "BODY-A"


def test_deactivate_skill():
    ctx = _ctx()
    ctx.activate_skill("a")
    assert ctx.deactivate_skill("a") is True
    assert ctx.active_skills == {}
    assert ctx.job_state.active_skill_names == []
    # Deactivating something not loaded returns False.
    assert ctx.deactivate_skill("a") is False


def test_rehydrate_skills_from_job_state():
    ctx = _ctx()
    # Simulate a resumed session: names persisted, bodies not yet loaded.
    ctx.job_state.active_skill_names = ["a", "c"]
    ctx.active_skills = {}
    ctx.rehydrate_skills()
    assert ctx.active_skills == {"a": "BODY-A", "c": "BODY-C"}


def test_rehydrate_drops_unknown_names():
    ctx = _ctx()
    ctx.job_state.active_skill_names = ["a", "ghost"]
    ctx.rehydrate_skills()
    assert ctx.active_skills == {"a": "BODY-A"}
    assert ctx.job_state.active_skill_names == ["a"]


def test_active_skill_names_persists_through_jobstate_roundtrip():
    state = JobState(description="test")
    state.active_skill_names = ["a", "b"]
    dumped = state.model_dump_json()
    restored = JobState.model_validate_json(dumped)
    assert restored.active_skill_names == ["a", "b"]
