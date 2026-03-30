"""Document generator tool — produces formatted Markdown documents."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from tools.base_tool import ToolResult
from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentGeneratorTool:
    """
    Creates Markdown documents and saves them to the output directory.

    Usage:
        gen = DocumentGeneratorTool(output_dir="output")
        result = gen.generate(
            title="Project Summary",
            content="## Overview\n\nThis project...",
            filename="summary.md",
        )
    """

    def __init__(self, output_dir: str = "output") -> None:
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        title: str,
        content: str,
        filename: str = "",
        metadata: dict | None = None,
    ) -> ToolResult:
        """
        Write a Markdown document with a standard header and the provided content.

        Args:
            title:    Document title (used in the H1 heading and YAML front-matter).
            content:  Main body in Markdown format.
            filename: Target filename. Defaults to a slugified version of title.
            metadata: Optional key-value pairs added to the YAML front-matter.

        Returns:
            ToolResult with the saved file path on success.
        """
        if not filename:
            filename = self._slugify(title) + ".md"
        if not filename.endswith(".md"):
            filename += ".md"

        path = self.output_dir / filename

        # Build YAML front-matter
        meta = {
            "title": title,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            **(metadata or {}),
        }
        front_matter = "---\n"
        for key, value in meta.items():
            front_matter += f"{key}: {value}\n"
        front_matter += "---\n\n"

        document = front_matter + f"# {title}\n\n" + content

        try:
            path.write_text(document, encoding="utf-8")
            logger.info("Document saved: %s", path)
            return ToolResult(
                success=True,
                output=f"Document saved to: {path}\n\n{document[:500]}{'...' if len(document) > 500 else ''}",
            )
        except OSError as exc:
            return ToolResult(success=False, output="", error=str(exc))

    # ──────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────

    @staticmethod
    def _slugify(text: str) -> str:
        """Convert a title to a safe filename slug."""
        slug = text.lower().strip()
        slug = "".join(c if c.isalnum() or c in "-_ " else "" for c in slug)
        slug = slug.replace(" ", "_")
        return slug[:60] or "document"
