"""Unit tests for utils.id_generator.generate_job_id."""

from __future__ import annotations

import tempfile
from pathlib import Path

from utils.id_generator import generate_job_id


def _dir_with_files(*filenames: str) -> Path:
    """Create a temp directory and touch the given filenames inside it."""
    d = Path(tempfile.mkdtemp())
    for name in filenames:
        (d / name).write_text("{}")
    return d


# ─────────────────────────────────────────────────────────────────────────────
# No existing sessions
# ─────────────────────────────────────────────────────────────────────────────


def test_returns_job_001_when_dir_does_not_exist(tmp_path):
    result = generate_job_id(str(tmp_path / "nonexistent"))
    assert result == "job-001"


def test_returns_job_001_when_dir_is_empty(tmp_path):
    result = generate_job_id(str(tmp_path))
    assert result == "job-001"


# ─────────────────────────────────────────────────────────────────────────────
# Sequential assignment
# ─────────────────────────────────────────────────────────────────────────────


def test_returns_job_002_when_001_exists():
    d = _dir_with_files("job-001.json")
    assert generate_job_id(str(d)) == "job-002"


def test_returns_next_sequential_id():
    d = _dir_with_files("job-001.json", "job-002.json", "job-003.json")
    assert generate_job_id(str(d)) == "job-004"


def test_zero_pads_to_three_digits():
    d = _dir_with_files(*[f"job-{i:03d}.json" for i in range(1, 10)])
    assert generate_job_id(str(d)) == "job-010"


# ─────────────────────────────────────────────────────────────────────────────
# Gap filling
# ─────────────────────────────────────────────────────────────────────────────


def test_fills_gap_in_sequence():
    # job-001 and job-003 exist — should return job-002
    d = _dir_with_files("job-001.json", "job-003.json")
    assert generate_job_id(str(d)) == "job-002"


def test_fills_first_gap_when_multiple_gaps():
    d = _dir_with_files("job-001.json", "job-003.json", "job-005.json")
    assert generate_job_id(str(d)) == "job-002"


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint files are ignored
# ─────────────────────────────────────────────────────────────────────────────


def test_ignores_checkpoint_files():
    # Checkpoint files have the form job-001_label.json (3 parts when split on '-')
    d = _dir_with_files("job-001_before_rollback.json")
    assert generate_job_id(str(d)) == "job-001"


def test_ignores_non_numeric_suffixes():
    d = _dir_with_files("job-abc.json")
    assert generate_job_id(str(d)) == "job-001"


def test_ignores_unrelated_json_files():
    d = _dir_with_files("config.json", "settings.json")
    assert generate_job_id(str(d)) == "job-001"
