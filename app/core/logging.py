"""Structured logging that intentionally excludes arbitrary message content."""

from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator, TextIO


_request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)
_SAFE_TEXT = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
_SAFE_STRING_FIELDS = {"component", "error_type", "outcome", "operation", "code"}
_SAFE_INTEGER_FIELDS = {"elapsed_ms", "schema_version"}


def new_request_id() -> str:
    """Create an opaque request identifier."""
    return str(uuid.uuid4())


@contextmanager
def request_context(request_id: str | None = None) -> Iterator[str]:
    """Set a request ID for logs emitted in this context."""
    value = request_id or new_request_id()
    token = _request_id.set(value)
    try:
        yield value
    finally:
        _request_id.reset(token)


def current_request_id() -> str | None:
    return _request_id.get()


def _safe_field(key: str, value: object) -> str | int | None:
    if key in _SAFE_INTEGER_FIELDS:
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    if key in _SAFE_STRING_FIELDS and isinstance(value, str) and _SAFE_TEXT.fullmatch(value):
        return value
    return None


class JsonLogFormatter(logging.Formatter):
    """Format only a narrow allowlist; never serialize `record.getMessage()`."""

    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "event", "application_event")
        if not isinstance(event, str) or not _SAFE_TEXT.fullmatch(event):
            event = "application_event"
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": event,
            "request_id": getattr(record, "request_id", None) or current_request_id(),
        }
        for key in _SAFE_STRING_FIELDS | _SAFE_INTEGER_FIELDS:
            safe_value = _safe_field(key, getattr(record, key, None))
            if safe_value is not None:
                payload[key] = safe_value
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_logging(level: str = "INFO", *, stream: TextIO | None = None) -> logging.Logger:
    """Configure one application handler using safe structured events."""
    logger = logging.getLogger("repo_chat")
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(stream or sys.stderr)
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    return logger


def log_event(logger: logging.Logger, event: str, **fields: object) -> None:
    """Log a fixed event name and allowlisted metadata, excluding message text."""
    logger.info("event", extra={"event": event, "request_id": current_request_id(), **fields})

