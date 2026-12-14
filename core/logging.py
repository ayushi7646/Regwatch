"""structlog setup: JSON logs, request_id via contextvars, secret redaction."""

import logging
import re
from collections.abc import MutableMapping
from typing import Any

import structlog

_SECRET_KEY = re.compile(r"(api[_-]?key|password|passwd|secret|token|authorization|dsn)", re.I)
REDACTED = "***"


def redact_secrets(_logger: Any, _method: str, event_dict: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    """Mask any log field whose name looks like a credential, at any nesting depth."""

    def _walk(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: REDACTED if _SECRET_KEY.search(str(k)) else _walk(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_walk(v) for v in obj]
        return obj

    for key in list(event_dict):
        event_dict[key] = REDACTED if _SECRET_KEY.search(key) else _walk(event_dict[key])
    return event_dict


def configure_logging(level: str, json_logs: bool) -> None:
    renderer: Any = structlog.processors.JSONRenderer() if json_logs else structlog.dev.ConsoleRenderer()
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            redact_secrets,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level)),
        cache_logger_on_first_use=True,
    )
