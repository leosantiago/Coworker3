"""File manager tool — scoped read/write access to the workspace directory."""

from __future__ import annotations

from pathlib import Path

from tools.base_tool import ToolResult
from utils.logger import get_logger

logger = get_logger(__name__)


class FileManagerTool:
    """
    Provides read and write access to files within a sandboxed workspace.

    All paths are resolved relative to the workspace directory. Path traversal
    attempts (e.g. "../../etc/passwd") are rejected.

    Usage:
        fm = FileManagerTool(workspace_dir="workspace")
        result = fm.write("notes.txt", "hello world")
        result = fm.read("notes.txt")
        files = fm.list_files()
    """

    def __init__(self, workspace_dir: str = "workspace") -> None:
        self.workspace = Path(workspace_dir).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    # ──────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────

    def read(self, relative_path: str) -> ToolResult:
        """Read and return the contents of a workspace file."""
        try:
            path = self._resolve(relative_path)
            if not path.exists():
                return ToolResult(
                    success=False, output="", error=f"File not found: {relative_path}"
                )
            content = path.read_text(encoding="utf-8")
            logger.debug("Read file: %s", path)
            return ToolResult(success=True, output=content)
        except PermissionError as exc:
            return ToolResult(success=False, output="", error=str(exc))

    def write(self, relative_path: str, content: str) -> ToolResult:
        """Write content to a workspace file, creating parent directories as needed."""
        try:
            path = self._resolve(relative_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            logger.debug("Wrote file: %s (%d chars)", path, len(content))
            return ToolResult(
                success=True,
                output=f"File written successfully: {relative_path} ({len(content)} chars)",
            )
        except OSError as exc:
            return ToolResult(success=False, output="", error=str(exc))

    def list_files(self, subdir: str = "") -> ToolResult:
        """Return a newline-separated list of files in the workspace (or a sub-directory)."""
        try:
            base = self._resolve(subdir) if subdir else self.workspace
            if not base.is_dir():
                return ToolResult(
                    success=False, output="", error=f"Not a directory: {subdir}"
                )
            files = sorted(
                str(p.relative_to(self.workspace))
                for p in base.rglob("*")
                if p.is_file()
            )
            if not files:
                return ToolResult(success=True, output="(workspace is empty)")
            return ToolResult(success=True, output="\n".join(files))
        except Exception as exc:
            return ToolResult(success=False, output="", error=str(exc))

    # ──────────────────────────────────────────────
    # Path safety
    # ──────────────────────────────────────────────

    def _resolve(self, relative_path: str) -> Path:
        """
        Resolve a relative path safely within the workspace.

        Raises ValueError if the resolved path escapes the workspace directory.
        """
        resolved = (self.workspace / relative_path).resolve()
        if not str(resolved).startswith(str(self.workspace)):
            raise ValueError(
                f"Path traversal attempt detected: {relative_path!r} "
                f"resolves outside workspace."
            )
        return resolved
