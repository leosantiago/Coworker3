"""JSON-based session persistence — save, load, list, and checkpoint job sessions."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from models.job import JobState
from utils.logger import get_logger

logger = get_logger(__name__)


class SessionManager:
    """
    Persists JobState objects as JSON files under a configurable directory.

    File layout:
        sessions/
            {job_id}.json               ← current state (overwritten on every save)
            {job_id}_{label}.json       ← named checkpoint snapshots (never overwritten)
    """

    def __init__(self, sessions_dir: str = "sessions") -> None:
        self.sessions_dir = Path(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    # ──────────────────────────────────────────────
    # Core CRUD
    # ──────────────────────────────────────────────

    def save(self, job_state: JobState) -> Path:
        """Persist the current job state. Returns the path written."""
        path = self._path(job_state.job_id)
        path.write_text(
            job_state.model_dump_json(indent=2), encoding="utf-8"
        )
        logger.debug("Session saved: %s", path)
        return path

    def load(self, job_id: str) -> Optional[JobState]:
        """Load a job state by ID. Returns None if the file does not exist."""
        path = self._path(job_id)
        if not path.exists():
            logger.warning("Session not found: %s", job_id)
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        logger.debug("Session loaded: %s", job_id)
        return JobState(**data)

    def delete(self, job_id: str) -> bool:
        """Delete a session file. Returns True if the file existed."""
        path = self._path(job_id)
        if path.exists():
            path.unlink()
            return True
        return False

    def list_sessions(self) -> list[dict]:
        """
        Return summary metadata for every saved session.

        Each entry contains: job_id, description, status, created_at, updated_at.
        """
        summaries = []
        for path in sorted(
            self.sessions_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            # Skip checkpoint snapshots (they contain an underscore after the job_id)
            if "_" in path.stem:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                summaries.append(
                    {
                        "job_id": data.get("job_id", path.stem),
                        "description": data.get("description", "")[:80],
                        "status": data.get("status", "unknown"),
                        "created_at": data.get("created_at", ""),
                        "updated_at": data.get("updated_at", ""),
                    }
                )
            except (json.JSONDecodeError, KeyError) as exc:
                logger.warning("Could not read session %s: %s", path, exc)
        return summaries

    # ──────────────────────────────────────────────
    # Checkpoints
    # ──────────────────────────────────────────────

    def checkpoint(self, job_state: JobState, label: str) -> Path:
        """
        Save a named snapshot of the current state without touching the main file.

        Useful before risky operations so the user can restore a specific point.
        """
        safe_label = label.replace(" ", "_").replace("/", "-")
        path = self.sessions_dir / f"{job_state.job_id}_{safe_label}.json"
        path.write_text(
            job_state.model_dump_json(indent=2), encoding="utf-8"
        )
        logger.debug("Checkpoint saved: %s", path)
        return path

    def list_checkpoints(self, job_id: str) -> list[dict]:
        """Return metadata for all checkpoint snapshots of a given job."""
        checkpoints = []
        for path in self.sessions_dir.glob(f"{job_id}_*.json"):
            label = path.stem[len(job_id) + 1 :]
            checkpoints.append(
                {
                    "label": label,
                    "path": str(path),
                    "modified": datetime.fromtimestamp(
                        path.stat().st_mtime
                    ).isoformat(),
                }
            )
        return sorted(checkpoints, key=lambda c: c["modified"])

    def load_checkpoint(self, job_id: str, label: str) -> Optional[JobState]:
        """Restore a named checkpoint. Returns None if not found."""
        safe_label = label.replace(" ", "_").replace("/", "-")
        path = self.sessions_dir / f"{job_id}_{safe_label}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return JobState(**data)

    # ──────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────

    def _path(self, job_id: str) -> Path:
        return self.sessions_dir / f"{job_id}.json"
