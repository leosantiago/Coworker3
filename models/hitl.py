"""Human-in-the-loop gate and decision models."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class HitlGate(BaseModel):
    """
    A pending approval gate presented to the user before a significant action.

    The Orchestrator creates a HitlGate before executing any task marked
    requires_approval=True. The job pauses until the user approves or rejects.
    """

    gate_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    task_id: str
    task_description: str
    proposed_action: str
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())


class HitlDecision(BaseModel):
    """A recorded human approval or rejection for a HITL gate."""

    gate_id: str
    task_id: str
    approved: bool
    user_comment: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
