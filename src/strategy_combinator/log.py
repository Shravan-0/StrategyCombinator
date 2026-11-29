"""Structured logging to console and logs/ (never inside C:/MarketData)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

_LOGGER_NAME = "strategy_combinator"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        extra = getattr(record, "context", None)
        if extra:
            payload["context"] = extra
        return json.dumps(payload, default=str)


def _make_formatter(json_logs: bool) -> logging.Formatter:
    if json_logs:
        return JsonFormatter()
    return logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s %(message)s", "%H:%M:%S"
    )


def _has_handler(logger: logging.Logger, kind: type[logging.Handler]) -> bool:
    return any(isinstance(handler, kind) for handler in logger.handlers)


def _has_console_handler(logger: logging.Logger) -> bool:
    return any(
        type(handler) is logging.StreamHandler and getattr(handler, "stream", None) is sys.stderr
        for handler in logger.handlers
    )


def configure_logging(
    log_dir: Path | None = None,
    level: int = logging.INFO,
    json_logs: bool = False,
    filename: str = "strategycombinator.log",
) -> logging.Logger:
    """Idempotently configure console logging and, when provided, a file handler.

    Modules call `get_logger()` at import time; the CLI later adds the project
    log directory, so file attachment must work after initial configuration.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    formatter = _make_formatter(json_logs)

    if not _has_console_handler(logger):
        console = logging.StreamHandler(stream=sys.stderr)
        console.setFormatter(formatter)
        logger.addHandler(console)

    if log_dir is not None and not _has_handler(logger, logging.FileHandler):
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / filename, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    if not logging.getLogger(_LOGGER_NAME).handlers:
        configure_logging()
    return logging.getLogger(f"{_LOGGER_NAME}.{name}" if name else _LOGGER_NAME)


def reset_logging() -> None:
    """Test helper: detach handlers so log files can be removed on Windows."""
    logger = logging.getLogger(_LOGGER_NAME)
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
