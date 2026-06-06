"""
Skill registry — the discovery + lazy-loading layer for procedural knowledge.

A Skill is a markdown procedure with frontmatter metadata. The registry mirrors
tools/tool_registry.py: it holds lightweight metadata (name, description,
triggers) that is cheap to inject into the Orchestrator prompt every turn, while
the full body is loaded only when a skill is activated via the load_skill tool.

Skills are deliberately NOT stored in the RAG vector store: they are whole
procedures that must reach the model intact, not chunked facts to be retrieved
by semantic similarity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Skill:
    """
    A single procedural skill loaded from a .md file.

    Attributes:
        name:        Unique identifier, e.g. "plan_office_relocation".
        description: One-line summary injected into the Orchestrator prompt.
        triggers:    Keywords/phrases hinting when this skill is relevant.
        phase_hint:  Domain phase this skill is most relevant to, or None.
        body_path:   Path to the .md file; body is read lazily.
    """

    name: str
    description: str
    triggers: list[str] = field(default_factory=list)
    phase_hint: Optional[str] = None
    body_path: Optional[Path] = None
    _body_cache: Optional[str] = None

    def load(self) -> str:
        """Return the skill body, reading and caching it from disk on first call."""
        if self._body_cache is None:
            if self.body_path is None:
                raise ValueError(f"Skill {self.name!r} has no body_path to load from.")
            self._body_cache = Path(self.body_path).read_text(encoding="utf-8")
        return self._body_cache

    def summary(self) -> dict[str, object]:
        """Lightweight metadata dict for prompt injection / listing (no body)."""
        return {
            "name": self.name,
            "description": self.description,
            "triggers": list(self.triggers),
            "phase_hint": self.phase_hint,
        }


class SkillRegistry:
    """
    Holds all skills discovered at startup and provides lookup helpers.

    Construct via SkillRegistry.from_directory(path) in normal use, or pass an
    explicit list of Skill objects (handy for tests).
    """

    def __init__(self, skills: list[Skill] | None = None) -> None:
        self._skills: dict[str, Skill] = {}
        for s in skills or []:
            self._skills[s.name] = s

    @classmethod
    def from_directory(cls, skills_dir: str | Path) -> "SkillRegistry":
        """Scan *skills_dir* for .md skill files and build a registry."""
        # Imported here to avoid a circular import (loader imports Skill from us).
        from skills.loader import load_all

        return cls(load_all(Path(skills_dir)))

    # ──────────────────────────────────────────────
    # Lookup
    # ──────────────────────────────────────────────

    def get(self, name: str) -> Optional[Skill]:
        """Return the Skill with the given name, or None."""
        return self._skills.get(name)

    def names(self) -> list[str]:
        """Return all registered skill names, sorted."""
        return sorted(self._skills.keys())

    def __len__(self) -> int:
        return len(self._skills)

    def __contains__(self, name: object) -> bool:
        return name in self._skills

    def list_descriptions(self) -> list[dict[str, object]]:
        """Return metadata summaries for every skill, sorted by name."""
        return [self._skills[n].summary() for n in self.names()]

    def find_by_trigger(self, text: str) -> list[Skill]:
        """
        Return skills whose name or any trigger appears (case-insensitively) in
        *text*. Ordered by registry name for determinism. Best-effort hint only —
        the LLM still decides what to load.
        """
        haystack = text.lower()
        hits: list[Skill] = []
        for name in self.names():
            skill = self._skills[name]
            candidates = [skill.name.replace("_", " ")] + list(skill.triggers)
            if any(c.lower() in haystack for c in candidates if c):
                hits.append(skill)
        return hits

    def render_catalog(self) -> str:
        """
        Render a compact, prompt-friendly catalog of all skills (descriptions
        only, no bodies). Used for Option-B injection into the system prompt.
        Returns an empty string when no skills are registered.
        """
        if not self._skills:
            return ""
        lines = ["AVAILABLE SKILLS (call load_skill to activate one):"]
        for name in self.names():
            s = self._skills[name]
            trig = f" — triggers: {', '.join(s.triggers)}" if s.triggers else ""
            lines.append(f"  • {s.name}: {s.description}{trig}")
        return "\n".join(lines)
