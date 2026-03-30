"""Logging configuration for Coworker3."""

import logging
import sys
from pathlib import Path


def setup_logging(level: str = "WARNING", log_file: str | None = None) -> None:
    """
    Configure the root logger with a console handler and an optional file handler.

    Args:
        level:    Logging level string, e.g. "DEBUG", "INFO", "WARNING".
        log_file: If provided, also write logs to this file path.
    """
    numeric_level = getattr(logging, level.upper(), logging.WARNING)

    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stderr),
    ]

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named logger. Use this instead of logging.getLogger() directly."""
    return logging.getLogger(name)
