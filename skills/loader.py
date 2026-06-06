"""
Frontmatter parser and disk loader for skill .md files.

A skill file looks like this:

    ---
    name: plan_office_relocation
    description: Methodology for planning a corporate office relocation.
    triggers: office relocation, office move, relocate office
    phase_hint: Planning
    ---

    # Body — free-form markdown describing the procedure.

The parser is hand-rolled (no PyYAML dependency) and accepts only simple
`key: value` lines plus the `triggers` list as a comma-separated string.
"""

from __future__ import annotations

from pathlib import Path

from skills.skill_registry import Skill
from utils.logger import get_logger

logger = get_logger(__name__)


_FRONTMATTER_DELIM = "---"


def parse_frontmatter(text: str) -> tuple[dict[str, object], str]:
    """
    Split a markdown document into (frontmatter_dict, body_text).

    Returns ({}, original_text) if no frontmatter block is present.
    Raises ValueError if the frontmatter is malformed (opening `---` with no closing).
    """
    stripped = text.lstrip()
    if not stripped.startswith(_FRONTMATTER_DELIM):
        return {}, text

    # Find the closing delimiter
    lines = stripped.splitlines()
    if not lines or lines[0].strip() != _FRONTMATTER_DELIM:
        return {}, text

    closing_idx = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == _FRONTMATTER_DELIM:
            closing_idx = i
            break

    if closing_idx is None:
        raise ValueError(
            "Skill frontmatter has an opening '---' but no closing '---'."
        )

    fm_lines = lines[1:closing_idx]
    body = "\n".join(lines[closing_idx + 1 :]).lstrip("\n")

    fm: dict[str, object] = {}
    for raw in fm_lines:
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Malformed frontmatter line (no ':'): {raw!r}")
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if key == "triggers":
            # Comma-separated list. Empty becomes [].
            fm[key] = [t.strip() for t in value.split(",") if t.strip()]
        else:
            fm[key] = value

    return fm, body


def load_skill_file(path: Path) -> Skill:
    """
    Load and parse a single skill .md file. Raises ValueError on missing required fields.
    """
    text = path.read_text(encoding="utf-8")
    fm, body = parse_frontmatter(text)

    name = fm.get("name")
    description = fm.get("description")
    if not name or not isinstance(name, str):
        raise ValueError(f"Skill at {path} is missing required field: name")
    if not description or not isinstance(description, str):
        raise ValueError(f"Skill at {path} is missing required field: description")

    triggers = fm.get("triggers") or []
    if not isinstance(triggers, list):
        raise ValueError(f"Skill at {path}: 'triggers' must be a comma-separated list")

    phase_hint_raw = fm.get("phase_hint")
    phase_hint = phase_hint_raw if isinstance(phase_hint_raw, str) and phase_hint_raw else None

    return Skill(
        name=name,
        description=description,
        triggers=triggers,
        phase_hint=phase_hint,
        body_path=path,
        _body_cache=body,  # we already read it; cache to avoid a second read
    )


def load_all(skills_dir: Path) -> list[Skill]:
    """
    Scan *skills_dir* for .md files and load each as a Skill.

    Files without frontmatter, with malformed frontmatter, or with missing
    required fields are skipped with a logged warning — never raised — so a
    single broken skill cannot break startup.
    """
    skills_dir = Path(skills_dir)
    if not skills_dir.exists() or not skills_dir.is_dir():
        logger.warning("Skills directory %s does not exist; no skills loaded.", skills_dir)
        return []

    out: list[Skill] = []
    for path in sorted(skills_dir.glob("*.md")):
        try:
            skill = load_skill_file(path)
            out.append(skill)
            logger.info("Loaded skill %r from %s", skill.name, path.name)
        except ValueError as exc:
            logger.warning("Skipping %s: %s", path.name, exc)
        except OSError as exc:
            logger.warning("Could not read %s: %s", path.name, exc)
    return out
