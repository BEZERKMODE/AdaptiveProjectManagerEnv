"""
Structured (key=value) logging for the server, with request and episode ids.

- RequestIdMiddleware gives every HTTP request and WebSocket connection a
  request id (the client's X-Request-ID header if it is a sane token, else a
  new one), keeps it in a context variable for the duration, and echoes it in
  the X-Request-ID response header (HTTP).
- log_event() writes one record with an event name and fields as attributes
  (record.event, record.episode_id, ...), adding the current request id. The
  environment uses it for reset and step; it never logs observations at INFO.
- configure_logging() sends the "apm_env" loggers to stderr in key=value
  form, at the level in APM_LOG_LEVEL (default INFO). build_app() calls it.

A line looks like:
    ts=2026-12-03T10:15:02.114+00:00 level=INFO logger=apm_env.server.environment
    event=reset request_id=5f0c... episode_id=8b1e... task_id=easy total_days=12

Every reset and step of a WebSocket connection shares the connection's
request id; episode_id tells its episodes apart.
"""

import json
import logging
import os
import re
import sys
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Mapping, MutableMapping, Optional

LOG_LEVEL_VAR = "APM_LOG_LEVEL"
DEFAULT_LOG_LEVEL = "INFO"
LOGGER_NAME = "apm_env"
REQUEST_ID_HEADER = "x-request-id"

# The request id of the HTTP request / WebSocket connection being handled
request_id_var: ContextVar[Optional[str]] = ContextVar("apm_request_id", default=None)

_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")

# Attributes every LogRecord has; anything else on a record came from `extra`
_BLANK_RECORD = logging.LogRecord("", 0, "", 0, "", None, None)
_STANDARD_ATTRS = frozenset(_BLANK_RECORD.__dict__) | {"message", "asctime", "taskName"}


def current_request_id() -> Optional[str]:
    """The request id of the request being handled, or None outside one."""
    return request_id_var.get()


def log_event(logger: logging.Logger, level: int, event: str, **fields: Any) -> None:
    """Log ``event`` with ``fields`` (and the current request id) as record attributes."""
    if logger.isEnabledFor(level):
        extra = {"event": event, "request_id": current_request_id(), **fields}
        logger.log(level, event, extra=extra)


def _format_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        value = round(value, 6)
    text = value if isinstance(value, str) else str(value)
    if text == "" or any(c in text for c in ' ="\n\t'):
        return json.dumps(text)
    return text


class KeyValueFormatter(logging.Formatter):
    """Format a record as ``ts=... level=... logger=... key=value ...``."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc)
        pairs: Dict[str, Any] = {
            "ts": ts.isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
        }
        extra = {k: v for k, v in record.__dict__.items() if k not in _STANDARD_ATTRS}
        if "event" not in extra:
            pairs["msg"] = record.getMessage()
        pairs.update(extra)
        line = " ".join(f"{key}={_format_value(value)}" for key, value in pairs.items())
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


class _StderrHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Writes to whatever sys.stderr is at emit time (it may be replaced, e.g. by pytest)."""

    def __init__(self) -> None:
        super().__init__()

    @property
    def stream(self) -> Any:
        return sys.stderr

    @stream.setter
    def stream(self, value: Any) -> None:
        pass


def log_level_from_env(environ: Optional[Mapping[str, str]] = None) -> int:
    """
    Read the log level from APM_LOG_LEVEL (a level name such as "debug" or "WARNING").

    Raises:
        ValueError: If the variable names no logging level.
    """
    environ = os.environ if environ is None else environ
    raw = environ.get(LOG_LEVEL_VAR, "").strip() or DEFAULT_LOG_LEVEL
    level = logging.getLevelName(raw.upper())
    if not isinstance(level, int):
        raise ValueError(
            f"{LOG_LEVEL_VAR} must be a logging level such as DEBUG, INFO or WARNING, got {raw!r}"
        )
    return level


def configure_logging(level: Optional[int] = None) -> logging.Logger:
    """
    Send the apm_env loggers to stderr as key=value lines.

    Idempotent: calling it again replaces the handler it installed. level
    defaults to APM_LOG_LEVEL. The records do not propagate to the root
    logger, so they are not printed twice when the root has handlers too.
    """
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        if getattr(handler, "_apm_structured", False):
            logger.removeHandler(handler)
    handler = _StderrHandler()
    handler.setFormatter(KeyValueFormatter())
    setattr(handler, "_apm_structured", True)
    logger.addHandler(handler)
    logger.setLevel(log_level_from_env() if level is None else level)
    logger.propagate = False
    return logger


Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class RequestIdMiddleware:
    """Pure ASGI middleware that sets request_id_var for each request/connection."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        request_id = None
        for name, value in scope.get("headers", []):
            if name.decode("latin-1").lower() == REQUEST_ID_HEADER:
                candidate = value.decode("latin-1")
                if _VALID_REQUEST_ID.fullmatch(candidate):
                    request_id = candidate
                break
        if request_id is None:
            request_id = uuid.uuid4().hex

        async def send_with_header(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((REQUEST_ID_HEADER.encode(), request_id.encode()))
                message["headers"] = headers
            await send(message)

        token = request_id_var.set(request_id)
        try:
            await self.app(scope, receive, send_with_header)
        finally:
            request_id_var.reset(token)
