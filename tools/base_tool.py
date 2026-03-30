"""Shared base types for all tool implementations."""

from dataclasses import dataclass


@dataclass
class ToolResult:
    """
    Standard return type for every tool implementation.

    Attributes:
        success: True if the tool executed without errors.
        output:  The main output string returned to the LLM.
        error:   Error message when success=False, empty string otherwise.
    """

    success: bool
    output: str
    error: str = ""

    def to_string(self, max_chars: int = 5000) -> str:
        """
        Format the result as a string suitable for returning to an LLM.

        Truncates output if it exceeds max_chars.
        """
        if not self.success:
            return f"[Error] {self.error}"
        text = self.output
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n... [truncated — {len(self.output)} chars total]"
        return text
