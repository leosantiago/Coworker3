"""
Sequential job ID generator.

Scans the sessions directory for existing IDs and returns the next one.
IDs have the form  job-001, job-002, job-003, ...
"""

from __future__ import annotations

from pathlib import Path


def generate_job_id(sessions_dir: str = "sessions") -> str:
    """
    Return the next sequential job ID.

    Scans the sessions directory for files named job-NNN.json and returns
    the next unused number. Starts at job-001 if no sessions exist yet.

    Args:
        sessions_dir: Path to the directory that stores session JSON files.
    """
    path = Path(sessions_dir)
    used: set[int] = set()

    if path.exists():
        for f in path.glob("job-*.json"):
            # Filename format: job-NNN.json  (no checkpoint suffix)
            stem = f.stem  # e.g. "job-007"
            parts = stem.split("-")
            if len(parts) == 2:
                try:
                    used.add(int(parts[1]))
                except ValueError:
                    pass

    next_num = 1
    while next_num in used:
        next_num += 1

    return f"job-{next_num:03d}"
