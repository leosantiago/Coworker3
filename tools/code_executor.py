"""Code execution tool — runs Python code in an isolated subprocess."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from tools.base_tool import ToolResult
from utils.logger import get_logger

logger = get_logger(__name__)


class CodeExecutorTool:
    """
    Executes Python code strings in a subprocess and captures stdout/stderr.

    The code runs in a separate process so it cannot directly access or mutate
    the main process's state. A configurable timeout prevents runaway scripts.

    Usage:
        executor = CodeExecutorTool(timeout=30, max_output_chars=5000)
        result = executor.run('print("hello world")')
    """

    def __init__(self, timeout: int = 30, max_output_chars: int = 5000) -> None:
        self.timeout = timeout
        self.max_output_chars = max_output_chars

    def run(self, code: str) -> ToolResult:
        """
        Write code to a temp file, execute it, and return combined stdout/stderr.

        Args:
            code: Valid Python source code to execute.

        Returns:
            ToolResult with success=True and combined output, or success=False
            with the error message.
        """
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(code)
            tmp_path = Path(tmp.name)

        try:
            proc = subprocess.run(
                [sys.executable, str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            output = proc.stdout + proc.stderr
            if not output:
                output = "(no output)"

            if len(output) > self.max_output_chars:
                output = (
                    output[: self.max_output_chars]
                    + f"\n... [truncated — {len(output)} chars total]"
                )

            success = proc.returncode == 0
            logger.debug("Code executed (returncode=%d)", proc.returncode)
            return ToolResult(
                success=success,
                output=output,
                error="" if success else f"Process exited with code {proc.returncode}",
            )

        except subprocess.TimeoutExpired:
            logger.warning("Code execution timed out after %ds", self.timeout)
            return ToolResult(
                success=False,
                output="",
                error=f"Execution timed out after {self.timeout} seconds.",
            )
        except Exception as exc:
            logger.exception("Unexpected error during code execution")
            return ToolResult(success=False, output="", error=str(exc))
        finally:
            tmp_path.unlink(missing_ok=True)
