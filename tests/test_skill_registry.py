"""Tests for the skills registry, frontmatter parser, and disk loader."""

from __future__ import annotations

import pytest

from skills.loader import load_all, load_skill_file, parse_frontmatter
from skills.skill_registry import Skill, SkillRegistry


# ─────────────────────────────────────────────────────────────────────────────
# Frontmatter parsing
# ─────────────────────────────────────────────────────────────────────────────


def test_parse_frontmatter_basic():
    text = (
        "---\n"
        "name: demo\n"
        "description: A demo skill.\n"
        "triggers: foo, bar, baz qux\n"
        "phase_hint: Planning\n"
        "---\n"
        "\n"
        "# Body\n"
        "Some procedure text.\n"
    )
    fm, body = parse_frontmatter(text)
    assert fm["name"] == "demo"
    assert fm["description"] == "A demo skill."
    assert fm["triggers"] == ["foo", "bar", "baz qux"]
    assert fm["phase_hint"] == "Planning"
    assert body.startswith("# Body")


def test_parse_frontmatter_no_block_returns_original():
    text = "# Just a markdown file\nNo frontmatter here."
    fm, body = parse_frontmatter(text)
    assert fm == {}
    assert body == text


def test_parse_frontmatter_empty_triggers():
    text = "---\nname: x\ndescription: y\ntriggers:\n---\nbody"
    fm, _ = parse_frontmatter(text)
    assert fm["triggers"] == []


def test_parse_frontmatter_unclosed_raises():
    text = "---\nname: x\ndescription: y\n\nbody with no closing delimiter"
    with pytest.raises(ValueError, match="no closing"):
        parse_frontmatter(text)


def test_parse_frontmatter_malformed_line_raises():
    text = "---\nname: x\nthis line has no colon\n---\nbody"
    with pytest.raises(ValueError, match="no ':'"):
        parse_frontmatter(text)


# ─────────────────────────────────────────────────────────────────────────────
# load_skill_file
# ─────────────────────────────────────────────────────────────────────────────


def _write_skill(tmp_path, filename, text):
    p = tmp_path / filename
    p.write_text(text, encoding="utf-8")
    return p


def test_load_skill_file_happy_path(tmp_path):
    p = _write_skill(
        tmp_path,
        "demo.md",
        "---\nname: demo\ndescription: A demo.\ntriggers: a, b\nphase_hint: Build\n---\nBODY",
    )
    skill = load_skill_file(p)
    assert skill.name == "demo"
    assert skill.description == "A demo."
    assert skill.triggers == ["a", "b"]
    assert skill.phase_hint == "Build"
    assert skill.load() == "BODY"


def test_load_skill_file_missing_name_raises(tmp_path):
    p = _write_skill(tmp_path, "bad.md", "---\ndescription: no name\n---\nbody")
    with pytest.raises(ValueError, match="missing required field: name"):
        load_skill_file(p)


def test_load_skill_file_missing_description_raises(tmp_path):
    p = _write_skill(tmp_path, "bad.md", "---\nname: x\n---\nbody")
    with pytest.raises(ValueError, match="missing required field: description"):
        load_skill_file(p)


def test_load_skill_no_phase_hint_is_none(tmp_path):
    p = _write_skill(tmp_path, "demo.md", "---\nname: d\ndescription: dd\n---\nbody")
    skill = load_skill_file(p)
    assert skill.phase_hint is None
    assert skill.triggers == []


# ─────────────────────────────────────────────────────────────────────────────
# load_all (directory scan)
# ─────────────────────────────────────────────────────────────────────────────


def test_load_all_skips_malformed(tmp_path):
    _write_skill(tmp_path, "good.md", "---\nname: good\ndescription: ok\n---\nbody")
    _write_skill(tmp_path, "bad.md", "---\nname: bad\n---\nbody")  # no description
    _write_skill(tmp_path, "notskill.md", "# just markdown, no frontmatter")
    skills = load_all(tmp_path)
    names = {s.name for s in skills}
    assert "good" in names
    assert "bad" not in names  # skipped, not raised


def test_load_all_missing_dir_returns_empty(tmp_path):
    assert load_all(tmp_path / "does_not_exist") == []


# ─────────────────────────────────────────────────────────────────────────────
# SkillRegistry
# ─────────────────────────────────────────────────────────────────────────────


def _registry():
    return SkillRegistry(
        [
            Skill(name="reloc", description="Office relocation.",
                  triggers=["office move", "relocate office"], phase_hint="Planning"),
            Skill(name="sb", description="Service bulletin.",
                  triggers=["service bulletin"], phase_hint="Planning"),
        ]
    )


def test_registry_get_and_names():
    reg = _registry()
    assert reg.get("reloc").description == "Office relocation."
    assert reg.get("missing") is None
    assert reg.names() == ["reloc", "sb"]
    assert len(reg) == 2
    assert "reloc" in reg


def test_registry_list_descriptions_has_no_body():
    reg = _registry()
    descs = reg.list_descriptions()
    assert len(descs) == 2
    assert set(descs[0].keys()) == {"name", "description", "triggers", "phase_hint"}


def test_registry_find_by_trigger():
    reg = _registry()
    hits = reg.find_by_trigger("We need to relocate office to a new building")
    assert [s.name for s in hits] == ["reloc"]
    # name-with-underscores fallback
    hits2 = reg.find_by_trigger("let's plan a service bulletin")
    assert [s.name for s in hits2] == ["sb"]


def test_registry_render_catalog():
    reg = _registry()
    cat = reg.render_catalog()
    assert "AVAILABLE SKILLS" in cat
    assert "reloc" in cat and "sb" in cat
    assert "triggers:" in cat


def test_registry_empty_catalog_is_blank():
    assert SkillRegistry([]).render_catalog() == ""


# ─────────────────────────────────────────────────────────────────────────────
# Seed skills on disk
# ─────────────────────────────────────────────────────────────────────────────


def test_seed_skills_load_from_repo():
    reg = SkillRegistry.from_directory("skills")
    assert "plan_office_relocation" in reg
    assert "plan_service_bulletin" in reg
    reloc = reg.get("plan_office_relocation")
    # Body loads and contains the 6-phase methodology markers
    body = reloc.load()
    assert "Phase 1 — Preparation" in body
    assert "Phase 6 — Closure" in body
